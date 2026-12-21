import io
from collections import Counter
import pandas as pd
import chess.pgn
from collect_phase8 import build_plan,day_bounds,accept_game,collect,WINDOWS
from pgn_quality import CompleteGameBuilder
from phase8_pipeline import evaluate,validate_identity,validate_chronology
import numpy as np
import pytest

def game(result='1-0',day='2026.11.05',white='alice',black='bob',marker=None):
    marker=result if marker is None else marker
    text=f'[Site "https://lichess.org/abcd1234"]\n[White "{white}"]\n[Black "{black}"]\n[WhiteElo "1500"]\n[BlackElo "1400"]\n[UTCDate "{day}"]\n[UTCTime "12:00:00"]\n[Result "{result}"]\n\n1. e4 e5 {marker}\n'
    return chess.pgn.read_game(io.StringIO(text),Visitor=CompleteGameBuilder)

def test_all_results_accepted_without_test_balancing():
    for result in ['1-0','0-1','1/2-1/2']:
        ok,_=accept_game(game(result), 'test','2026-11-05',set(),set(),{},Counter(),{},5)
        assert ok

def test_rejects_duplicate_other_split_incomplete_and_wrong_day():
    g=game()
    assert not accept_game(g,'test','2026-11-05',{'abcd1234'},set(),{},Counter(),{},5)[0]
    assert not accept_game(g,'test','2026-11-05',set(),set(),{'alice':'train'},Counter(),{},5)[0]
    assert not accept_game(game(marker='*'),'test','2026-11-05',set(),set(),{},Counter(),{},5)[0]
    assert not accept_game(g,'test','2026-11-10',set(),set(),{},Counter(),{},5)[0]

def test_plan_is_deterministic_disjoint_and_test_unfiltered():
    data=pd.DataFrame([{'white':f'player{i}','black':f'other{i}','white_rating':1000+i*10,'black_rating':1500+i} for i in range(100)])
    a=build_plan(data);b=build_plan(data);assert a.equals(b)
    assert not a.user.duplicated().any()
    assert a[a.split=='test'].perfType.isna().all()
    assert all(row.date in WINDOWS[row.split] for row in a.itertuples(index=False))
    start,end=day_bounds('2026-11-05');assert end-start==86400000-1

def test_sampling_plan_crosses_dates_and_training_cadences():
    data=pd.DataFrame([{'white':f'player{i}','black':f'other{i}','white_rating':[1000,1400,1800,2200][i%4],
                        'black_rating':[2200,1800,1400,1000][i%4]} for i in range(1000)])
    plan=build_plan(data)
    for _,g in plan[plan.split=='train'].groupby('date'):
        assert set(g.perfType)=={'rapid','classical','blitz'}
    for _,g in plan[plan.split=='test'].groupby('date'):
        assert set(g['sort'])=={'asc','desc'}

def test_macro_f1_includes_absent_draw_class():
    result=evaluate([0,2],np.array([[.8,.1,.1],[.1,.1,.8]]))
    assert result['support_draw']==0 and abs(result['f1_macro']-2/3)<1e-12

def test_identity_and_time_separation():
    validate_identity('new',['alice','bob'],'test',{'old'},set(),{'other':'train'})
    with pytest.raises(ValueError):validate_identity('old',['alice','bob'],'test',{'old'},set(),{})
    with pytest.raises(ValueError):validate_identity('new',['alice','bob'],'test',set(),set(),{'bob':'train'})
    validate_chronology({'train':(1,2),'calibration':(3,4),'validation':(5,6),'test':(7,8)})
    with pytest.raises(ValueError):validate_chronology({'train':(1,3),'calibration':(3,4),'validation':(5,6),'test':(7,8)})

def test_bounded_collector_rejects_cross_split_player_in_memory():
    class MemoryFile(io.StringIO):
        def __init__(self,root,name,mode):
            super().__init__(root.files.get(name,'') if mode in ['r','a'] else '')
            self.root=root;self.name=name
            if mode=='a':self.seek(0,2)
        def close(self):self.root.files[self.name]=self.getvalue();super().close()
    class Child:
        def __init__(self,root,name):self.root=root;self.name=name
        def open(self,*a,**kw):return MemoryFile(self.root,self.name,a[0] if a else 'r')
        def exists(self):return self.name in self.root.files
        def is_file(self):return self.exists()
        def read_text(self,**kw):return self.root.files[self.name]
        def write_text(self,text,**kw):self.root.files[self.name]=text
    class MemoryDir:
        def __init__(self):self.files={};self.created=False
        def exists(self):return self.created
        def mkdir(self,**kw):self.created=True
        def __truediv__(self,name):return Child(self,name)
    def pgn(gid,white,black,date,result):
        return f'[Site "https://lichess.org/{gid}"]\n[White "{white}"]\n[Black "{black}"]\n[WhiteElo "1500"]\n[BlackElo "1400"]\n[UTCDate "{date}"]\n[UTCTime "12:00:00"]\n[Result "{result}"]\n\n1. e4 e5 {result}\n\n'
    class Response:
        status_code=200
        def __init__(self,text):self.body=text.encode()
        def raise_for_status(self):pass
        def iter_content(self,size):yield self.body
        def close(self):pass
    class Session:
        def __init__(self,n=0):self.headers={};self.n=n
        def get(self,*a,**kw):
            self.n+=1
            if self.n==1:return Response(pgn('game0001','alice','charlie','2026.08.08','1-0'))
            return Response(pgn('game0002','bob','charlie','2026.11.05','0-1')+pgn('game0003','bob','dan','2026.11.05','1/2-1/2'))
        def close(self):pass
    plan=pd.DataFrame([{'user':'alice','split':'train','date':'2026-08-08','perfType':'rapid','sort':'asc'},
                       {'user':'bob','split':'test','date':'2026-11-05','perfType':None,'sort':'asc'}])
    out=MemoryDir();first=collect(plan,out,set(),max_requests=1,delay=0,session=Session())
    assert first['next_plan_index']==1
    report=collect(plan,out,set(),max_requests=1,delay=0,session=Session(1),resume=True)
    assert report['games']=={'train':1,'test':1} and report['rejections']['joueur_autre_partition']==1
    assert report['distributions']['test']['results']=={'1/2-1/2':1}
    assert report['requests']==2 and report['next_plan_index']==2

def test_rate_limit_waits_before_one_retry():
    class Child:
        def __init__(self,root,name):self.root=root;self.name=name
        def write_text(self,text,**kw):self.root.files[self.name]=text
    class Directory:
        def __init__(self):self.files={}
        def exists(self):return False
        def mkdir(self,**kw):pass
        def __truediv__(self,name):return Child(self,name)
    class Response:
        def __init__(self,status):self.status_code=status
        def close(self):pass
        def raise_for_status(self):pass
        def iter_content(self,size):return iter([])
    class Session:
        def __init__(self):self.headers={};self.calls=0
        def get(self,*a,**kw):self.calls+=1;return Response(429 if self.calls==1 else 200)
        def close(self):pass
    plan=pd.DataFrame([{'user':'alice','split':'test','date':'2026-11-05','perfType':None,'sort':'asc'}]);waits=[];session=Session()
    result=collect(plan,Directory(),set(),max_requests=2,delay=0,session=session,sleep=waits.append)
    assert session.calls==2 and waits==[60] and result['requests']==2
