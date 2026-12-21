"""Synchronous UCI transport for Windows environments blocking asyncio named pipes."""
import os
import subprocess
import chess.engine

class SyncUCI:
    def __init__(self,path):
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        self.proc=subprocess.Popen([str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                   text=True,bufsize=1,creationflags=flags)
        self.id={}; self._send('uci')
        for line in self._until('uciok'):
            if line.startswith('id name '): self.id['name']=line[8:]
            elif line.startswith('id author '): self.id['author']=line[10:]
    def _send(self,s):
        self.proc.stdin.write(s+'\n');self.proc.stdin.flush()
    def _until(self,marker):
        while True:
            line=self.proc.stdout.readline()
            if not line: raise RuntimeError('Moteur UCI arrêté prématurément')
            line=line.strip()
            if line==marker or (marker=='bestmove' and line.startswith('bestmove ')): break
            yield line
    def configure(self,options):
        for k,v in options.items(): self._send(f'setoption name {k} value {v}')
        self._send('isready');list(self._until('readyok'))
    def analyse(self,board,limit,info=None):
        self._send('position fen '+board.fen())
        if limit.nodes: budget=f'nodes {limit.nodes}'
        elif limit.depth: budget=f'depth {limit.depth}'
        elif limit.time: budget=f'movetime {int(limit.time*1000)}'
        else: raise ValueError('Budget UCI absent')
        self._send('go '+budget);score=None
        for line in self._until('bestmove'):
            parts=line.split()
            if len(parts)>4 and parts[0]=='info' and 'score' in parts:
                i=parts.index('score')
                if i+2<len(parts) and parts[i+1] in ('cp','mate'):
                    if 'upperbound' in parts[i+3:i+5] or 'lowerbound' in parts[i+3:i+5]: continue
                    value=int(parts[i+2]);v=chess.engine.Cp(value) if parts[i+1]=='cp' else chess.engine.Mate(value)
                    score=chess.engine.PovScore(v,board.turn)
        if score is None: raise RuntimeError('Aucun score UCI retourné')
        return {'score':score}
    def close(self):
        if self.proc.poll() is None:
            self._send('quit')
            try:self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.proc.stdin.close();self.proc.stdout.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
