"""Resolve one site JSON after copying a clean bundle to a new Windows computer."""
from pathlib import Path
import argparse
import json
import sys

B=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--python',type=Path)
    args=parser.parse_args();site=read(B/'deployment_site.json')
    def resolve(value):
        value=str(value).replace('{bundle_root}',str(B)).replace('{data_root}',str(data) if 'data' in locals() else '')
        path=Path(value);return path.resolve() if path.is_absolute() else (B/path).resolve()
    data=Path(site['data_root']);data=data.resolve() if data.is_absolute() else (B/data).resolve()
    def location(value):
        path=Path(str(value).replace('{bundle_root}',str(B)).replace('{data_root}',str(data)))
        return path.resolve() if path.is_absolute() else (B/path).resolve()
    if data==B or data.is_relative_to(B/'nonchiprc') or (B/'nonchiprc').is_relative_to(data):
        raise ValueError('data_root must be separate from the nonchiprc program folder')
    sys.path.insert(0,str(B/'nonchiprc/tools'))
    from data_root_bootstrap import active_entries
    if active_entries(data):raise ValueError('Close 01/02/10/20/23/25 before applying site settings')
    settings_path=B/'nonchiprc/config/deployment.json';settings=read(settings_path)
    previous=Path(settings['data_root']).resolve()
    if previous!=data and any((data/'engine/runtime').glob('**/model_registry.json')):
        raise ValueError('Existing production model state needs a separate migration; site setup will not rewrite it')
    python=args.python.resolve() if args.python else location(site['python'])
    if not python.is_file():raise FileNotFoundError('Install the environment first, or set deployment_site.json python: '+str(python))
    backbone=location(site['backbone'])
    for name in ['model.safetensors','config.json','preprocessor_config.json']:
        if not (backbone/name).is_file():
            raise FileNotFoundError(f'Missing {backbone/name}. Run 00_Download_Backbone.bat for the default backbone or copy the required files into this directory.')
    initial=location(site['initial_ok_root']);review=location(site['manual_review_root'])
    aoi=location(site['aoi_inbox']);output=location(site['json_output'])
    settings.update(data_root=str(data),python=str(python),backbone=str(backbone),initial_ok_root=str(initial))
    settings['manual_review']['root']=str(review)
    settings['ok_collector']['output_root']=str(initial)
    write(settings_path,settings)
    for p in [B/'nonchiprc/config/production_ks.json',B/'nonchiprc/config/product_template.json']:
        raw=read(p);raw['paths']['backbone']=str(backbone);write(p,raw)
    for p in (data/'engine/config').glob('**/*.json'):
        raw=read(p)
        if 'paths' in raw and 'backbone' in raw['paths']:
            raw['paths']['backbone']=str(backbone);write(p,raw)
    tri_path=B/'nonchiprc/config/tri_integration.json';tri=read(tri_path)
    tri['paths'].update(aoi_inbox=str(aoi),json_output=str(output));write(tri_path,tri)
    chip_path=B/'chiprc/config.json';chip=read(chip_path)
    for key,relative in dict(xml_input='tri/branches/chiprc/aoi',image_input='tri/branches/chiprc/aoi',
        xml_output='tri/results/chiprc',archive_dir='chiprc/archive',state_db='chiprc/runtime/jobs.sqlite3',log_dir='chiprc/logs').items():
        chip['paths'][key]=str(data/relative)
    chip['review']['output_dir']=str(data/'chiprc/review')
    chip['http'].update(host=site.get('chiprc_host','127.0.0.1'),port=int(site.get('chiprc_port',8011)))
    write(chip_path,chip);write(B/'runtimes.json',dict(chiprc_python=str(python)))
    for path in [data,initial,review,aoi,output,data/'tri/branches/chiprc/aoi',data/'tri/results/chiprc']:
        path.mkdir(parents=True,exist_ok=True)
    write(B/'SITE_CONFIGURED.json',dict(bundle_root=str(B),data_root=str(data),python=str(python),
        backbone=str(backbone),aoi_inbox=str(aoi),json_output=str(output),mode='production_no_replay_guards'))
    print(json.dumps(dict(status='CONFIGURED',data_root=str(data),python=str(python),
        aoi_inbox=str(aoi),json_output=str(output)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
