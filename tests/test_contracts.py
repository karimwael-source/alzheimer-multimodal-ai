"""Synthetic contract fixtures only; these tests are not scientific experiments."""
import unittest
import importlib
import tempfile
from pathlib import Path
import numpy as np


class ScientificContracts(unittest.TestCase):
    def module(self, name):
        try:
            return importlib.import_module('alzheimer.' + name)
        except ImportError as exc:
            self.fail('Required implementation is not yet available: ' + str(exc))

    def test_text_excludes_diagnosis_and_identifiers(self):
        m = self.module('data')
        self.assertEqual(m.clinical_text({'sex': 'female', 'weight_kg': 72}),
                         'Recorded sex female. Recorded weight 72 kilograms.')
        with self.assertRaises(ValueError):
            m.clinical_text({'sex': 'female', 'diagnosis': 'AD'})

    def test_demographic_scope_is_rejected(self):
        m = self.module('data')
        records = [dict(patient_id='S'+str(i), label=c, clinical={'sex':'female', 'weight_kg':70},
                        mri_paths=['fixture.npy'], visit_id='one', provenance={'source_label':c,
                        'mri_patient_id':'S'+str(i),'clinical_patient_id':'S'+str(i),
                        'mri_visit_id':'one','clinical_visit_id':'one','dataset_url':'https://example.invalid/synthetic-test'})
                   for c in m.CLASSES for i in range(m.CLASSES.index(c)*4, m.CLASSES.index(c)*4+4)]
        with self.assertRaisesRegex(ValueError, 'demographic'):
            m.validate_records(records, check_files=False)
        for record in records: record['clinical']['mmse']=24
        m.validate_records(records, check_files=False)
        records[1]['patient_id'] = records[0]['patient_id']
        with self.assertRaisesRegex(ValueError, 'Duplicate patient'):
            m.validate_records(records, check_files=False)

    def test_wrong_patient_or_visit_pairing_is_rejected(self):
        m=self.module('data')
        records=[dict(patient_id=f'S{i}',visit_id='v1',label=m.CLASSES[i//4],mri_paths=['fixture.npy'],
                 clinical={'mmse':24},provenance=dict(dataset_url='https://example.invalid/synthetic-test',
                 mri_patient_id=f'S{i}',clinical_patient_id=f'S{i}',mri_visit_id='v1',clinical_visit_id='v1'))
                 for i in range(12)]
        records[0]['provenance']['clinical_visit_id']='v2'
        with self.assertRaisesRegex(ValueError,'pairing'):
            m.validate_records(records,check_files=False)

    def test_three_class_split_has_disjoint_patient_sets(self):
        m = self.module('data')
        labels=np.array([0]*4+[1]*10+[2]*10)
        split=m.patient_split(labels,42)
        self.assertEqual(len(split),24)
        for s in ['train','validation','test']:
            self.assertEqual(set(labels[split==s]),{0,1,2})
        self.assertEqual((split[:4]=='train').sum(),2)
        self.assertEqual((split[:4]=='test').sum(),1)

    def test_transform_training_only(self):
        m=self.module('learning')
        images=np.arange(40,dtype=float).reshape(5,8)
        text=['weight seventy','female sixty','male eighty','unseenword ninety','raretest only']
        prep=m.fit_preprocessing(images,text,np.array([0,1,2]))
        self.assertNotIn('unseenword',prep['tfidf'].vocabulary_)
        np.testing.assert_allclose(prep['scaler'].mean_,images[:3].mean(0))

    def test_cohort_stratification_keeps_both_control_sources(self):
        m=self.module('data');y=np.array([0]*24+[1]*24+[2]*24)
        source=np.array(['A']*12+['B']*12+['B']*24+['A']*24)
        split=m.patient_split(y,42,source)
        for partition in ['train','validation','test']:
            self.assertEqual(set(source[(y==0)&(split==partition)]),{'A','B'})
            self.assertEqual(set(y[split==partition]),{0,1,2})

    def test_normalization_handles_constant_slice(self):
        m=self.module('features')
        self.assertEqual(m.normalize_slice(np.ones((12,12))).sum(),0)
        out=m.normalize_slice(np.arange(100).reshape(10,10))
        self.assertEqual(out.dtype,np.uint8)
        self.assertEqual(out.shape,(10,10))

    def test_model_checkpoint_roundtrip(self):
        m=self.module('learning');import torch
        torch.manual_seed(4)
        model=m.MultimodalNet([8,5],(0,1));model.eval()
        arrays=[torch.randn(3,8),torch.randn(3,5)]
        expected=model(arrays).detach().numpy()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'m.pt';torch.save(model.state_dict(),path)
            restored=m.MultimodalNet([8,5],(0,1));restored.load_state_dict(torch.load(path,weights_only=True));restored.eval()
            np.testing.assert_allclose(restored(arrays).detach().numpy(),expected)

    def test_known_metrics_and_paired_difference(self):
        m=self.module('metrics')
        y=np.array([0,1,2,0,1,2]);p=np.eye(3)[y]*.8+.2/3
        result=m.summarize(y,p)
        self.assertAlmostEqual(result['macro_f1'],1)
        paired=m.paired_bootstrap(y,p,p,100,42)
        self.assertEqual(paired['macro_f1_difference'],{'low':0.,'high':0.,'replicates':100})

    def test_float32_csv_roundoff_is_normalized_but_bad_probabilities_fail(self):
        m=self.module('metrics');y=np.array([0,1,2])
        p=(np.eye(3)*.7+.1).astype(np.float32).astype(np.float64)
        self.assertEqual(m.summarize(y,p)['accuracy'],1)
        with self.assertRaises(ValueError):m.summarize(y,p*.8)

    def test_test_labels_cannot_change_fitting_or_early_stopping(self):
        m=self.module('train');rng=np.random.default_rng(91)
        arrays=[rng.normal(size=(12,4)).astype(np.float32),rng.normal(size=(12,3)).astype(np.float32)]
        y=np.array([0,1,2]*4);train=np.arange(6);validation=np.arange(6,9)
        first=m.fit_network(arrays,y,train,validation,(0,1),7)
        changed=y.copy();changed[9:]=(changed[9:]+1)%3
        second=m.fit_network(arrays,changed,train,validation,(0,1),7)
        np.testing.assert_allclose(first[1],second[1],rtol=0,atol=0)
        self.assertEqual(first[3],second[3])


if __name__=='__main__': unittest.main()
