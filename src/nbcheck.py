import sys, nbformat
nb = nbformat.read(sys.argv[1], 4); full = len(sys.argv) > 2
executed = sum(1 for c in nb.cells if c.cell_type == "code" and c.get("execution_count"))
total = sum(1 for c in nb.cells if c.cell_type == "code")
print(f"executed {executed}/{total} code cells")
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        if o.output_type == "error": print("ERROR cell", i, o.ename, o.evalue[:600])
        elif full and o.output_type == "stream": print(f"--- [{i}]", o.text[:2500])
        elif full and "text/plain" in o.get("data", {}) and "image/png" not in o.get("data", {}): print(f"--- [{i}] =", o["data"]["text/plain"][:3000])
