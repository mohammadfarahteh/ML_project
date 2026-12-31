"""Foreground launcher with an append-only console log."""
from pathlib import Path
import sys
import traceback
import replicate


class Tee:
    def __init__(self,original,log):self.original=original;self.log=log
    def write(self,text):self.original.write(text);self.log.write(text);self.log.flush()
    def flush(self):self.original.flush();self.log.flush()
    def __getattr__(self,name):return getattr(self.original,name)


if __name__=='__main__':
    original_out,original_err=sys.stdout,sys.stderr
    with (Path(__file__).parent/'training-console.log').open('a',encoding='utf-8') as output:
        sys.stdout=Tee(original_out,output);sys.stderr=Tee(original_err,output)
        try:replicate.main(sys.argv[1:] or ['all'])
        except Exception:
            traceback.print_exc()
            print('Training stopped. Preserve the checkpoints and resolve the error above before resuming.',file=sys.stderr)
            sys.exit(1)
        finally:sys.stdout,sys.stderr=original_out,original_err
