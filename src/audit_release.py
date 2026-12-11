"""Independent publication-file checks using only the Python standard library."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as E
import json, math, ast
ROOT=Path(__file__).resolve().parents[1]
RELEASE=ROOT.parents[1] if (ROOT.parents[1]/'FIGURES').is_dir() else ROOT
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}

def cells(path):
    with ZipFile(path) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(v.itertext()) for v in E.fromstring(z.read('xl/sharedStrings.xml'))]
        sheet=E.fromstring(z.read('xl/worksheets/sheet1.xml'));out={}
        for c in sheet.findall('.//s:sheetData/s:row/s:c',NS):
            kind=c.get('t');v=c.find('s:v',NS)
            if kind=='inlineStr':value=''.join(c.find('s:is',NS).itertext())
            elif kind=='s':value=shared[int(v.text)]
            elif kind=='b':value=v.text=='1'
            elif v is None:value=None
            elif kind in ['str','e']:value=v.text
            else:value=float(v.text)
            out[c.get('r')]=value
        return out

def column(n):
    s=''
    while n:n,r=divmod(n-1,26);s=chr(65+r)+s
    return s

def audit_workbooks():
    books=json.loads((ROOT/'outputs/publication_tables.json').read_text(encoding='utf-8'))
    books.append(dict(name='Table_of_Materials.xlsx',title='Table of Materials',rows=json.loads((ROOT/'environment/materials.json').read_text(encoding='utf-8'))))
    checked=0
    for b in books:
        actual=cells(RELEASE/'TABLES'/b['name'])
        assert actual.get('A1')==b['title'],b['name']
        for i,row in enumerate(b['rows'],3):
            for j,expected in enumerate(row,1):
                address=column(j)+str(i);value=actual.get(address)
                if expected is None:assert value is None,(b['name'],address,value)
                elif isinstance(expected,(int,float)) and not isinstance(expected,bool):assert isinstance(value,(int,float)) and math.isclose(value,expected,rel_tol=2e-14,abs_tol=1e-25),(b['name'],address,value,expected)
                else:assert value==expected,(b['name'],address,value,expected)
                checked+=1
        expected_nonempty=1+sum(v is not None for row in b['rows'] for v in row)
        assert sum(v is not None for v in actual.values())==expected_nonempty,b['name']
    return dict(workbooks=len(books),source_cells_checked=checked)

def main():
    validation=json.loads((ROOT/'outputs/validation.json').read_text())
    facts=json.loads((ROOT/'outputs/publication_facts.json').read_text())
    assert validation['passed'] and validation['runs']==1644 and validation['coverage']['passed']
    assert facts['all_runs']==1644 and facts['validation_runs']==1644
    report=dict(numerical_records=1644,workbooks=audit_workbooks())
    for f in (ROOT/'src').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
    figures=sorted((RELEASE/'FIGURES').glob('*.pdf'));assert len(figures)==8
    for f in figures:
        payload=f.read_bytes()
        assert payload.startswith(b'%PDF-') and b'/Type /Page' in payload and payload.rstrip().endswith(b'%%EOF'),f.name
    docs=[]
    for name in ['Manuscript_JoVE.docx','伪单调变分不等式残差控制惯性外梯度算法的实现与数值验证/伪单调变分不等式残差控制惯性外梯度算法的实现与数值验证.docx']:
        with ZipFile(RELEASE/name) as z:
            assert z.testzip() is None;doc=E.fromstring(z.read('word/document.xml'))
            text=' '.join(doc.itertext())
            assert len(doc.findall('.//m:oMath',NS))==11
            assert len(doc.findall('.//m:sSub',NS))>20
            assert not doc.findall('.//w:tbl',NS)
            assert all('Method '+str(i) in text for i in range(1,7))
            assert all(s in text for s in ['SUMMARY','ABSTRACT','INTRODUCTION','PROTOCOL','RESULTS','DISCUSSION','REFERENCES'])
            assert all(s in text for s in ['1644','450','1080'])
            assert not any(bad in text for bad in ['None.',':None','TODO','TBD'])
            sec=doc.find('.//w:sectPr',NS);assert sec is not None
            assert sec.find('w:lnNumType',NS).get('{'+NS['w']+'}restart')=='continuous'
            docs.append(dict(name=name,equations=11,native_subscripts=len(doc.findall('.//m:sSub',NS))))
    report.update(figures=8,documents=docs,passed=True)
    (ROOT/'outputs/release_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
