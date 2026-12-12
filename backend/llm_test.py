"""One-shot LLM translation probe for the "llm" translator path.

Run detached (Start-Process) with KAMI_TRANSLATOR=llm and a long
KAMI_LLM_TIMEOUT: the strata server on :8080 runs --parallel 1 and may be
busy serving the agent session, so the request can queue. Read the verdict
from llm_test_result.txt once the session goes idle.
"""
import time

import server  # config picks up KAMI_TRANSLATOR / KAMI_LLM_TIMEOUT from env

t0 = time.time()
out = server.translate(
    'Hello everyone, and welcome to the live stream. Tonight we are testing '
    'real-time subtitles running on a local AI model.',
    'en', 'zh-TW',
)
with open('llm_test_result.txt', 'w', encoding='utf-8') as f:
    f.write(f'translator={server.TRANSLATOR} elapsed={time.time() - t0:.2f}s\nout={out}\n')
print('probe done')
