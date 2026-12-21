"""Execute notebook cells in-process with IPython when kernel ACL setup is unavailable."""
import nbformat
import sys
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

path=sys.argv[1] if len(sys.argv)>1 else 'Chess_Phase9.ipynb'
destination=sys.argv[2] if len(sys.argv)>2 else path
nb=nbformat.read(path,as_version=4); shell=InteractiveShell.instance(); count=0
for cell in nb.cells:
    if cell.cell_type!='code':continue
    count+=1
    with capture_output(stdout=True,stderr=True,display=True) as captured:
        result=shell.run_cell(cell.source,store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f'Cellule {count}: {result.error_before_exec or result.error_in_exec}')
    outputs=[]
    if captured.stdout:outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
    if captured.stderr:outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
    for output in captured.outputs:
        outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    cell.execution_count=count;cell.outputs=outputs
nbformat.write(nb,destination)
print(f'{count} cellules exécutées avec IPython ; sorties enregistrées dans {destination}')
