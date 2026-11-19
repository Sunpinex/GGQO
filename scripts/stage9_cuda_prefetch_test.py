import ctypes, sys
cu = ctypes.CDLL("libcuda.so.1")
cu.cuInit(0)
cnt = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(cnt))
print("devices", cnt.value)

class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

for dev in range(cnt.value):
    ctx = ctypes.c_void_p()
    rc = cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
    if rc != 0:
        print("ctx fail", dev, rc); continue
    for mib in (16, 512):
        ptr = ctypes.c_ulonglong()
        rc = cu.cuMemAllocManaged(ctypes.byref(ptr), ctypes.c_size_t(mib*1024*1024), 1)
        if rc != 0:
            print("alloc fail", dev, mib, rc); continue
        loc = CUmemLocation(1, dev)  # CU_MEM_LOCATION_TYPE_DEVICE=1
        rc = cu.cuMemPrefetchAsync(ctypes.c_void_p(ptr.value), ctypes.c_size_t(mib*1024*1024),
                                   loc, None, ctypes.c_void_p(0))
        print("dev", dev, "mib", mib, "prefetch_rc", rc)
        cu.cuMemFree(ctypes.c_void_p(ptr.value))
    cu.cuCtxDestroy_v2(ctx)
