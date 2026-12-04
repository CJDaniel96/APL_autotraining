"""One serial inference child per deployment worker; no image-feature disk cache."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from common import gpu_policy

RESPONSE_PREFIX = '__KS_INFERENCE_RESPONSE__'


class InferenceSession:

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.process = None

    def _start(self):
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError(
                    'Inference session exited unexpectedly; no automatic batch replay'
                )
            return
        settings_path = self.root / 'config/deployment.json'
        settings = (
            json.loads(settings_path.read_text(encoding='utf-8-sig'))
            if settings_path.exists()
            else {}
        )
        environment = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUTF8='1',
            PYTHONIOENCODING='utf-8',
            KS_GPU_POLICY=gpu_policy(settings),
        )
        if settings.get('multi_product'):
            environment.update(
                KS_GPU_SCHEDULER_DIR=str(self.root / 'runtime/gpu_scheduler'),
                KS_WORKLOAD_ROLE='foreground',
            )
        host = self.root / 'deployment/inference_host.py'
        if not host.is_file():
            host = Path(__file__).with_name('inference_host.py')
        self.process = subprocess.Popen(
            [
                sys.executable,
                '-B',
                '-u',
                '-X',
                'utf8',
                str(host),
                '--root',
                str(self.root),
            ],
            cwd=self.root / 'autotraining',
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=environment,
        )

    def execute(self, command, log):
        request_id = uuid.uuid4().hex
        with Path(log).open('a', encoding='utf-8') as stream:
            try:
                self._start()
                stream.write(
                    f'Persistent inference session PID={self.process.pid}\n'
                )
                stream.flush()
                self.process.stdin.write(
                    json.dumps(dict(id=request_id, command=command)) + '\n'
                )
                self.process.stdin.flush()
                # Engine and review-sampler output shares this pipe. Only a matching,
                # reserved response ends the request; all other output stays in its batch log.
                for line in self.process.stdout:
                    if line.startswith(RESPONSE_PREFIX):
                        response = json.loads(line[len(RESPONSE_PREFIX) :])
                        if response.get('id') != request_id:
                            raise RuntimeError(
                                'Inference session response identity mismatch'
                            )
                        if not response.get('ok'):
                            raise RuntimeError(
                                response.get(
                                    'error', 'Inference session failed'
                                )
                            )
                        stream.write(
                            f'Inference request completed; PID={self.process.pid}\n'
                        )
                        return
                    stream.write(line)
                    stream.flush()
                raise RuntimeError(
                    'Inference session exited before completing the batch'
                )
            except BaseException:
                self.close(abort=True)
                raise

    def close(self, *, abort=False):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                if abort:
                    process.terminate()
                else:
                    process.stdin.close()  # EOF releases DINO and the whole CUDA context.
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        finally:
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    stream.close()
