import ctypes, os, select, struct
class Notifier:
    """Darwin notification listener registered in this process (notify_register_file_descriptor)."""

    def __init__(self, key):
        self.lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        f = self.lib.notify_register_file_descriptor
        f.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        f.restype = ctypes.c_uint32
        self.lib.notify_cancel.argtypes = [ctypes.c_int]
        fd, tok = ctypes.c_int(-1), ctypes.c_int(-1)
        st = f(key.encode(), ctypes.byref(fd), 0, ctypes.byref(tok))
        if st != 0:
            raise RuntimeError("notify_register_file_descriptor status %d" % st)
        self.fd, self.token = fd.value, tok.value

    def wait(self, timeout):
        r, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if not r:
            return None
        data = os.read(self.fd, 4)
        return struct.unpack(">i", data)[0] if len(data) == 4 else -1

    def cancel(self):
        try:
            self.lib.notify_cancel(self.token)
        finally:
            try:
                os.close(self.fd)
            except OSError:
                pass


