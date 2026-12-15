"""Convert a '# %%' percent-format .py script into a Jupyter notebook.
Usage: python src/py2nb.py notebooks/01_build_dataset.py"""
import sys, re, nbformat
from pathlib import Path
src = Path(sys.argv[1]); text = src.read_text()
cells = []
for block in re.split(r'^# %%', text, flags=re.M)[1:]:
    header, _, body = block.partition('\n')
    if '[markdown]' in header:
        md = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.strip('\n').splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip('\n')))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbformat.write(nb, src.with_suffix('.ipynb'))
print('wrote', src.with_suffix('.ipynb'), len(cells), 'cells')
