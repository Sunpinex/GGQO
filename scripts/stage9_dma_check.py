import ctypes, time
lib = ctypes.CDLL("libnvidia-ml.so.1")
lib.nvmlInit_v2()
cnt = ctypes.c_uint(); lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
h = ctypes.c_void_p(); lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
for k in range(8):
    v = ctypes.c_uint()
    rc = lib.nvmlDeviceGetPcieThroughput(h, 0, ctypes.byref(v))
    print(k, "rc", rc, "tx", v.value)
    time.sleep(0.2)
