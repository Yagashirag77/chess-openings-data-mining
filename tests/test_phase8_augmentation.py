import json
import time
import pandas as pd
import pytest
from collect_phase8 import collect, retry_after_seconds


def test_retry_after_supports_seconds_dates_and_fallback():
    assert retry_after_seconds('120', now=0)==120
    assert retry_after_seconds('Thu, 01 Jan 1970 00:03:00 GMT', now=0)==180
    assert retry_after_seconds('invalid', now=0)==60


def test_rate_limit_is_checkpointed_and_resume_waits():
    class Child:
        def __init__(self,root,name): self.root=root; self.name=name
        def is_file(self): return self.name in self.root.files
        def read_text(self,**kwargs): return self.root.files[self.name]
        def write_text(self,text,**kwargs): self.root.files[self.name]=text
    class Directory:
        def __init__(self): self.files={}; self.created=False
        def exists(self): return self.created
        def mkdir(self,**kwargs): self.created=True
        def __truediv__(self,name): return Child(self,name)
    class Response:
        status_code=429
        headers={'Retry-After':'120'}
        def close(self): pass
    class Session:
        def __init__(self): self.headers={};self.calls=0
        def get(self,*args,**kwargs): self.calls+=1;return Response()
        def close(self): pass
    plan=pd.DataFrame([{'user':'alice','split':'test','date':'2026-11-05','perfType':None,'sort':'asc'}])
    directory=Directory(); session=Session()
    result=collect(plan,directory,set(),max_requests=1,delay=0,session=session)
    assert session.calls==1 and result['next_plan_index']==0
    saved=json.loads(directory.files['collecte.json'])
    assert saved['retry_after_until']>=time.time()+110
    next_session=Session()
    with pytest.raises(RuntimeError,match='429'):
        collect(plan,directory,set(),max_requests=1,delay=0,session=next_session,resume=True)
    assert next_session.calls==0
