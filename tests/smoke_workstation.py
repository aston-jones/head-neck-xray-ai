"""Live HTTP smoke test. Start app/app.py before running this file."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parents[1]

def main():
    with TemporaryDirectory(prefix='xray-smoke-') as tmp:
        app = Client('http://127.0.0.1:7860', download_files=tmp, verbose=False)
        policy_path=ROOT/'outputs/bone_refinement.json'
        policy=json.loads(policy_path.read_text()) if policy_path.exists() else None
        manifest = json.loads((ROOT/'data/processed/test.json').read_text())
        scan = ROOT/manifest[0]['source']
        support = 'General bone X-ray (research)'
        def get(*args):
            result = app.predict(*args, api_name='/review')
            assert len(result) == 6
            return result, json.loads(Path(result[-1]).read_text())
        result, data = get(handle_file(scan), None, support, 'Balanced review', .65)
        assert result[0] and result[2] is None
        if result[1] is None:
            assert 'No usable positive Grad-CAM signal' in data['findings']
        assert 0 <= data['fracture_score'] <= 1 and data['reference_annotation'] is None
        assert data['review_flag'] == (data['fracture_score'] >= data['threshold'])
        if policy:
            assert abs(data['threshold']-policy['thresholds']['Balanced review'])<1e-10
            method={'original':'MobileNetV3 Small','resnet18':'ResNet18','ensemble':'MobileNetV3 Small + ResNet18'}[policy['method']]
            assert data['model']==method+' / FracAtlas'
        assert 'Impression' in result[4] and 'not a diagnosis' in data['disclaimer']
        print('PASS public-dataset upload, score, explanation status, findings and downloadable JSON')
        result, data = get(handle_file(scan), 'Hand · fracture reference · IMG0004009', 'Cervical spine X-ray', 'Sensitivity first', .65)
        assert data['fracture_score'] is None and data['review_flag'] is None and result[1] is None
        assert data['impression'] == 'Not assessed.'
        print('PASS unsupported head/neck input yields no decision or heatmap')
        result, data = get(None, 'Hand · fracture reference · IMG0004009', 'Other / unsure', 'Sensitivity first', .65)
        assert result[2] and data['reference_annotation']['boxes_normalized_xyxy']
        assert all(0 < v < 1 for v in data['experimental_research_point_xy'])
        print('PASS public reference case, real annotation and experimental point')
        try:
            get(None, None, support, 'Sensitivity first', .65)
        except Exception as e:
            assert 'Upload' in str(e) and 'public reference case' in str(e), str(e)
            print('PASS empty input rejected')
        else:
            raise AssertionError('Empty input accepted')

if __name__ == '__main__':
    main()
