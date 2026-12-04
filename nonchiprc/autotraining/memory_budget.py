"""Available physical/commit memory without an optional monitoring dependency."""

import os


def available_bytes():
    try:
        if os.name == 'nt':
            import ctypes as c

            class Status(c.Structure):
                _fields_ = [('length', c.c_ulong), ('load', c.c_ulong)] + [
                    (name, c.c_ulonglong)
                    for name in [
                        'total_physical',
                        'available_physical',
                        'total_commit',
                        'available_commit',
                        'total_virtual',
                        'available_virtual',
                        'available_extended',
                    ]
                ]

            value = Status()
            value.length = c.sizeof(value)
            if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(value)):
                return min(value.available_physical, value.available_commit)
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, OSError, ValueError):
        return 2**63
