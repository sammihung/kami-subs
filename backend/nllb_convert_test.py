"""NLLB convert + test with faulthandler for native crash diagnosis."""
import sys, faulthandler, traceback
faulthandler.enable()
sys.path.insert(0, ".")
import server
try:
    b = server._get_nllb()
    print("bundle ready:", b is not None, flush=True)
    if b:
        print("en->zh-TW:", server._translate_nllb(
            "Hello everyone, this is a live stream test of the subtitle system.",
            "en", "zh-TW"), flush=True)
        print("zh->en:", server._translate_nllb(
            "各位觀眾,直播翻譯系統測試,一二三。", "zh", "en"), flush=True)
except BaseException:
    traceback.print_exc()
