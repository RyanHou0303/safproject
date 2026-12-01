from pathlib import Path
from itertools import islice
import databento as db

directory = Path(__file__).resolve().parent / "data"
path = next(iter(sorted(directory.glob("*.dbn.zst"))))
store = db.DBNStore.from_file(path)
try:
    print("File:", path.name)
    print("Dataset:", store.dataset, "schema:", store.schema)
    print("Symbols:", store.symbols)
    print("Mapping:", store.mappings)
    for record in islice(iter(store), 5):
        print(record)
finally:
    store.reader.close()
