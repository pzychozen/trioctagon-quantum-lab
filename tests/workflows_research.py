from pathlib import Path
import sys,time,json,tempfile,tkinter as tk
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_research import ResearchLab
from lab.research_trace import TraceWriter
from lab.research_learning import save_readout,load_readout
root=tk.Tk();root.withdraw();app=ResearchLab(root);checks={};beats=[]
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(10,beat)
root.after(10,beat)
def ready():
    end=time.monotonic()+90
    while time.monotonic()<end:
        root.update();time.sleep(.003)
        if not app.research_future and not app.future and not app.pending_init and not app.trace_future:return
    raise TimeoutError(app.research_status.get())
def check(name,value):checks[name]=bool(value);assert value,name
try:
    ready();check('advanced_optional_program_default',app.tabs.select()==str(app.pages['Program']))
    check('research_discoverable','Research' in app.pages)
    app.load_research_architecture();ready();check('load_existing_program_architecture',app.doc.name=='Order-sensitive memory')
    app.run_sequence_ui();ready();check('sequence_execution',app.research_result['status']=='completed')
    check('chronological_results_visible',len(app.result_table.get_children())==48)
    check('progress_does_not_block_tk',len(beats)>5)
    app.train_ui();ready();check('training_and_controls',len(app.research_result['metrics'])==4)
    check('held_out_visible',len(app.result_table.get_children())==4)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'readout.json';save_readout(path,app.readout);app.readout=load_readout(path);app.evaluate_readout_ui();ready();check('readout_reload_evaluation',app.research_result['status']=='completed')
        from lab.research_sequences import export_result
        output=Path(tmp)/'research.json';app.start_research('export',lambda:export_result(output,app.research_result));ready();check('json_csv_export',output.is_file() and output.with_suffix('.csv').stat().st_size>100)
        trace=Path(tmp)/'trace.jsonl';writer=TraceWriter(trace);writer(dict(kind='metric',completed=1,total=2,training_mse=.5,validation_mse=.6,parameters={'turn':.2}));app.trace_path=str(trace);app.follow_trace.set(True)
        deadline=time.monotonic()+3
        while time.monotonic()<deadline and app.trace_count<1:root.update();time.sleep(.01)
        check('external_trace_followed',app.trace_count==1)
        writer(dict(kind='metric',completed=2,total=2,training_mse=.2,validation_mse=.3,parameters={'turn':.3}));deadline=time.monotonic()+3
        while time.monotonic()<deadline and app.trace_count<2:root.update();time.sleep(.01)
        check('external_trace_updates',app.trace_count==2 and '0.3' in app.trace_label.get());app.follow_trace.set(False);ready()
    app.compare_ui();ready();check('architecture_ranking',len(app.research_result['ranking'])==3)
    app.branch_demo();ready();check('two_future_comparison',app.research_result['first_divergence']>5 and len(app.result_table.get_children())==11)
    app.run_sequence_ui();app.cancel_job();ready();check('cancel_job',app.research_result['status']=='cancelled')
    app.run_sequence_ui();ready();app.inspect_result();ready();check('reuse_timeline',app.tabs.select()==str(app.pages['Timeline']) and len(app.records)>1)
    check('parent_application_still_operates',app.session.index==len(app.session.doc.gates))
    print(json.dumps(dict(passed=True,checks=checks,heartbeats=len(beats),maximum_heartbeat_gap_seconds=max((b-a for a,b in zip(beats,beats[1:])),default=0),native_dialog_scope='Separate Windows manual-tool proof; callbacks here exercise the real worker and recorder.'),indent=2))
finally:app.close()
