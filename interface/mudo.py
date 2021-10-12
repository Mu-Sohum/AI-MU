import re
from pathlib import Path
from pdb import set_trace as trace
import subprocess
from logging import info
import logging

APP_ROOT=Path(__file__).parents[1]
todo_file=APP_ROOT/'todo.txt'
import re
exceptions=['\n', '', ' \n']
with open(todo_file, 'r') as todo:
# The following code is used to read the file:
    for line in todo:
        # Delete all human tasks
        line = re.sub(r"^.*(FIXME).*", '', line)
        line = re.sub(r"^.*(TODO).*", '', line)
        name = re.sub(r"^.*(def )",'',line)
        # Get the name of the AI task
        name = re.sub(r"([(].*[)]:)",'',name)
        name = re.sub(r"^.*( MU ).*", '', name)
        name = re.sub(r"^.*( MU)", '', name)
        # Create a new file for every AI task
        line = re.sub(r"^.*(MU)", '', line)
        mudo_file=APP_ROOT/'mudo.txt'
        with open(mudo_file, 'a') as f1:
            if name not in exceptions:
                # trace()
                # Write function name as header
                f1.write(f'NAME:{name}')
            else:
                pass
            # trace()
            if line not in exceptions:
                # Write the input lines
                f1.write(line)
# Send MUDO file to ml-tower
subprocess.run(["pscp", mudo_file, "fireball@192.168.8.117:/home/fireball/mesh-transformer-jax/"])
# Tell ml-tower to run write_code.py using mudo.txt
connection="fireball@192.168.8.117"
command='/home/fireball/miniconda3/bin/activate GPT-J; source /home/fireball/write_code.sh; write_code.sh'
subprocess.Popen(f"ssh {connection} bash -l {command}", shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).communicate()
mudo_file.unlink(missing_ok=True)

