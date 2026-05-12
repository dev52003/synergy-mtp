import sys
import re

with open('utils/model.py', 'r') as f:
    content = f.read()

content = content.replace("], stop=stop_after_attempt(3))) # not use for debug)", "])) # not use for debug")
content = content.replace("], stop=stop_after_attempt(3)))", "]))")

content = re.sub(r'(@retry\(wait=wait_chain\(\*\[([^]]+)\] \+\n[^]]+\] \+\n[^]]+\]\))', r'\1, stop=stop_after_attempt(3)', content)

with open('utils/model.py', 'w') as f:
    f.write(content)
