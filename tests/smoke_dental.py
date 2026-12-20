"""Live dental path tests. Run after training and starting the workstation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from gradio_client import Client, handle_file
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def main():
    metrics=json.loads((ROOT/'outputs/dental_metrics.json').read_text())
    refinement=ROOT/'outputs/dental_refinement.json'
    policy=json.loads(refinement.read_text()) if refinement.is_file() else {}
    expected=dict(zip(policy.get('test',{}),policy.get('choices',[])))
    example=metrics['examples'][0]; src=ROOT/example['path']
    with TemporaryDirectory(prefix='dental-smoke-') as tmp:
        client=Client('http://127.0.0.1:7860',download_files=tmp,verbose=False)
        original,marked,text,path=client.predict(handle_file(src),example['finding'],False,api_name='/dental_review')
        assert original and marked is None and 'Not assessed' in text
        assert json.loads(Path(path).read_text())['findings']==[]
        original,marked,text,path=client.predict(handle_file(src),None,True,api_name='/dental_review')
        data=json.loads(Path(path).read_text())
        assert original and marked and data['status']=='screened'
        assert example['finding'] in {a['finding'] for a in data['findings']}
        for found in data['findings']:
            x0,y0,x1,y1=found['box_xyxy_normalized']; assert 0<=x0<x1<=1 and 0<=y0<y1<=1
            if found['finding'] in expected:
                assert found['score']>=expected[found['finding']]['threshold']
                assert found['inference']==expected[found['finding']]['mode']
        assert Image.open(original).size==Image.open(marked).size
        assert data['not_assessed']==['Mandibular fracture','Cervical spine injury','Swallowed foreign bodies']
        print('PASS uploaded panoramic example yields real findings, valid boxes, and a JSON report; unconfirmed input is not assessed')
        public=client.predict(None,example['finding'],False,api_name='/dental_review')
        assert json.loads(Path(public[-1]).read_text())['status']=='screened'
        print('PASS bundled public test example route')

if __name__=='__main__': main()
