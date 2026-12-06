import argparse,io,json,subprocess,sys,traceback,unittest
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integration'))
import authority
authority.configure()
import numpy as np
import lab_core as lab
from qk4_sources import ROOT,verify_inputs,sha,AUTHORITY

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); out=p.parse_args().output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def save(name,data): (out/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    save('PRE_RUN.json',{'complex_tolerance':1e-10,'norm_leakage_tolerance':5e-12,'random_seed':2026120408,
         'source_hashes':{p.name:sha(p) for p in ROOT.glob('*.py')},'frozen_files':verify_inputs()})
    try:
        tests=unittest.defaultTestLoader.discover(str(ROOT/'tests')); stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(tests)
        (out/'TESTS.txt').write_text(stream.getvalue(),encoding='utf-8',newline='\n'); assert result.wasSuccessful(),stream.getvalue()
        cases=[]; full_cases=[]; exact=lab.exact_iterations()
        phase=np.array([-1j,np.exp(1j*np.pi/6),np.exp(1j*np.pi/6)])
        for method in lab.METHODS:
            phases=np.outer(phase,phase).ravel() if method=='native_mixer' else np.ones(9)*( -1 if method=='fourier_without_global_correction' else 1)
            for backend in ['logical','encoded']:
                sim=lab.QK3.RegisterSimulator(2,backend)
                for mark in range(9):
                    for k in range(4):
                        doc=lab.build('search',backend,divmod(mark,3),k,method); r=lab.run(doc)
                        a,b=float(Fraction(exact[k]['marked_coefficient'])),float(Fraction(exact[k]['other_coefficient']))
                        target=phases*np.array([a if j==mark else b for j in range(9)])
                        actual=lab.from_pairs(r['state_re_im'],sim.dimension); expected=sim.encode(target)
                        residual=float(np.max(abs(actual-expected)))
                        initial=lab.from_pairs(doc['initial_state_re_im'],sim.dimension)
                        restored=sim.apply(actual,lab.Circuit.from_dict(doc['circuit']).inverse())
                        inverse=float(np.max(abs(restored-initial)))
                        count0={'native_mixer':2,'retained_fourier':40,'fourier_without_global_correction':26}[method]
                        oracle=1+2*sum(x!=0 for x in divmod(mark,3)); expected_count=count0+k*(oracle+2*count0+1)
                        assert r['cost']['primitive_pulses']==expected_count and r['cost']['cross_register_pulses']==2*k
                        assert residual<=1e-10 and inverse<=1e-10 and abs(r['norm_squared']-1)<=5e-12 and r['complementary_weight']<=5e-12
                        assert abs(r['logical_probabilities'][mark]-exact[k]['probability'])<=1e-10
                        cases.append({'method':method,'backend':backend,'mark':list(divmod(mark,3)),'iterations':k,
                                      'exact_probability':exact[k]['marked_probability'],'actual_probability':r['logical_probabilities'][mark],
                                      'amplitude_error':residual,'inverse_error':inverse,'norm_squared':r['norm_squared'],
                                      'raw_decoded_mass':r['raw_decoded_probability_mass'],'complementary_weight':r['complementary_weight'],'cost':r['cost']})
                        full_cases.append({'case':len(cases)-1,'state_re_im':r['state_re_im'],'logical_amplitudes_re_im':r['logical_amplitudes_re_im'],'logical_phases':r['logical_phases']})
        save('SEARCH_CASES.json',cases); save('ACTUAL_AMPLITUDES.json',full_cases)
        # Independent dense 9x9 oracle only, never used by application execution.
        sim=lab.QK3.RegisterSimulator(2); initial=sim.basis((0,0)); prep=lab.preparation(sim,'native_mixer'); s=np.outer(phase,phase).ravel()/3
        oracle=np.eye(9); oracle[5,5]=-1; diffuser=np.eye(9)-2*np.outer(s,s.conj())
        direct=diffuser@oracle@diffuser@oracle@s
        expected=lab.run(lab.build())
        assert np.max(abs(direct-lab.from_pairs(expected['state_re_im'],9)))<1e-10
        correct=lab.Circuit.from_dict(lab.build()['circuit']); flip=sim.interaction(0,1,np.pi)
        d=prep.inverse()+flip+prep; reversed_sandwich=prep+flip+prep.inverse(); mark=sim.pair_phase(0,1,1,2,np.pi)
        wrong_mark=sim.pair_phase(0,1,2,1,np.pi)
        variants={'omitted_oracle':prep+d+d,'wrong_register':prep+wrong_mark+d+wrong_mark+d,
                  'reversed_diffuser_sandwich':prep+mark+reversed_sandwich+mark+reversed_sandwich}
        negatives={}
        target=sim.apply(initial,correct)
        for name,circuit in variants.items():
            x=sim.apply(initial,circuit); error=float(np.max(abs(x-target)))
            assert error>.1
            negatives[name]={'actual_amplitudes_re_im':lab.pairs(x),'complex_error':error,'marked_probability':float(abs(x[5])**2)}
        unchanged=sim.apply(initial,prep+d.inverse()+d.inverse())
        assert np.max(abs(unchanged-s))<1e-10
        one=sim.apply(initial,prep+mark+d)
        usual=-diffuser@oracle@s
        assert np.max(abs(usual+one))<1e-10 and np.max(abs(abs(usual)**2-abs(one)**2))<1e-10
        negatives['phase_equivalences']={'inverse_of_reflection_equals_reflection_on_code':True,
             'usual_diffuser_changes_one_iteration_global_sign_only':True,'probabilities_equal':True,
             'note':'Reversing the preparation sandwich is the negative control; inverting a reflection itself is not a failure.'}
        save('NEGATIVE_CONTROLS.json',negatives)
        # CLI uses new files outside the frozen application; no arbitrary code input.
        cli=[]
        cli_dir=out/'cli'; cli_dir.mkdir()
        def call(name,args,success=True):
            argv=[sys.executable,'-I','-B',str(ROOT/'app/lab_cli.py'),*map(str,args)]
            c=subprocess.run(argv,capture_output=True,text=True,encoding='utf-8')
            (cli_dir/(name+'_STDOUT.txt')).write_text(c.stdout,encoding='utf-8'); (cli_dir/(name+'_STDERR.txt')).write_text(c.stderr,encoding='utf-8')
            assert (c.returncode==0)==success,(name,c.stderr)
            cli.append({'name':name,'argv':argv,'exit_code':c.returncode})
            return json.loads(c.stdout) if success else None
        # CLI exports need to be outside ROOT; out is required to be a sibling for these checks.
        if out.is_relative_to(ROOT):
            exports=ROOT.parent/(out.name+'_cli_exports'); exports.mkdir(exist_ok=False)
        else: exports=cli_dir
        a=call('export',['--demo','search','--backend','encoded','--save-circuit',exports/'circuit.json','--output',exports/'result.json','--shots',1000,'--seed',42])
        b=call('import',['--backend','encoded','--load',exports/'circuit.json','--shots',1000,'--seed',42])
        assert a['state_re_im']==b['state_re_im'] and a['measurement']==b['measurement']
        call('wrong_backend',['--backend','logical','--load',exports/'circuit.json'],False)
        call('wrong_shots',['--shots',10001],False)
        call('ghz_encoded',['--demo','ghz','--backend','encoded'],False)
        malicious={'schema':'qk3.circuit/1','operations':[{'kind':'exec','python':'__import__("os").system("echo nope")'}]}
        (exports/'malformed.json').write_text(json.dumps(malicious),encoding='utf-8')
        call('malicious',['--load',exports/'malformed.json'],False)
        save('CLI_COMMANDS.json',cli)
        summary={'status':'PASS','application_unit_tests':result.testsRun,'search_cases':len(cases),
                 'maximum_complex_entry_error':max(c['amplitude_error'] for c in cases),
                 'maximum_norm_error':max(abs(c['norm_squared']-1) for c in cases),
                 'maximum_complementary_weight':max(c['complementary_weight'] for c in cases),
                 'maximum_inverse_error':max(c['inverse_error'] for c in cases),'exact_iterations':exact,
                 'CLI_cases':len(cli),'negative_control_cases':3,'frozen_inputs_unchanged':verify_inputs()}
        save('SUMMARY.json',summary); print(json.dumps(summary,indent=2))
    except Exception:
        (out/'FAILURE.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
if __name__=='__main__': main()
