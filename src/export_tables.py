"""Portable XLSX export using only Python's standard library.

The publication copies were authored and visually checked separately. This
script reproduces their numeric contents without a proprietary dependency.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape
import json, argparse

ROOT = Path(__file__).resolve().parents[1]
DEST = (ROOT.parents[1] if (ROOT.parents[1] / 'TABLES').is_dir() else ROOT) / 'TABLES'

def col(i):
    out = ''
    while i:
        i, r = divmod(i - 1, 26); out = chr(65 + r) + out
    return out

def write_xlsx(path, rows):
    cells = []
    for i, row in enumerate(rows, 1):
        cs = []
        for j, value in enumerate(row, 1):
            if value is None: continue
            addr = f'{col(j)}{i}'
            if isinstance(value, bool):
                cs.append(f'<c r="{addr}" t="b"><v>{int(value)}</v></c>')
            elif isinstance(value, (float, int)):
                cs.append(f'<c r="{addr}"><v>{value}</v></c>')
            else:
                cs.append(f'<c r="{addr}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>')
        cells.append(f'<row r="{i}">'+''.join(cs)+'</row>')
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    parts = {
        '[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        '_rels/.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        'xl/workbook.xml': f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Results" sheetId="1" r:id="rId1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/worksheets/sheet1.xml': f'<worksheet xmlns="{ns}"><sheetData>'+''.join(cells)+'</sheetData></worksheet>'
    }
    with ZipFile(path, 'w', ZIP_DEFLATED) as z:
        for name, data in parts.items(): z.writestr(name, data.encode('utf-8'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=DEST);args=parser.parse_args()
    dest=args.output_dir;dest.mkdir(parents=True,exist_ok=True)
    books = json.loads((ROOT/'outputs/publication_tables.json').read_text(encoding='utf-8'))
    for book in books: write_xlsx(dest/book['name'], [[book['title']]+[None]*(len(book['rows'][0])-1),[None]*len(book['rows'][0])]+book['rows'])
    materials = ROOT/'environment/materials.json'
    if materials.exists():
        rows=json.loads(materials.read_text(encoding='utf-8'))
        write_xlsx(dest/'Table_of_Materials.xlsx', [['Table of Materials',None,None,None],[None]*4]+rows)
    print('Exported numeric XLSX contents from saved publication data')

if __name__ == '__main__': main()
