from pathlib import Path
import sys,time,json,tempfile,tkinter as tk
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_program import ProgramLab
from lab.program_examples import example
root=tk.Tk();root.withdraw();app=ProgramLab(root);checks={}
def ready():
    end=time.monotonic()+30
    while time.monotonic()<end:
        root.update();time.sleep(.003)
        if app.error:raise AssertionError(app.error)
        if app.session and not app.future and not app.pending_init:return
    raise TimeoutError(app.status.get())
def check(k,v):checks[k]=bool(v);assert v,k
try:
    ready();check('active_experiment_named',app.title.get()=='Circular memory');check('example_selector_not_misleading',app.demo.get()=='Choose an example…')
    check('program_first_visible',app.tabs.select()==str(app.pages['Program']));check('rounded_named_output_table',len(app.output_table.get_children())==2)
    check('remaining_capacity_visible','remaining:' in app.program_status.get());app.load_demo();check('placeholder_rejected','Choose an example' in app.status.get())
    root.deiconify();root.geometry('1024x680');root.update();check('small_window_scrollbars',app.workspace_view.xview()[1]<1 and app.workspace_view.yview()[1]<1)
    app.workspace_view.xview_moveto(1);app.workspace_view.yview_moveto(1);root.update();check('scroll_to_hidden_controls',app.workspace_view.xview()[0]>0 and app.workspace_view.yview()[0]>0)
    app.show_document('USER_MANUAL.md');root.update();check('offline_documentation',len([w for w in root.winfo_children() if isinstance(w,tk.Toplevel)])==1)
    for w in root.winfo_children():
        if isinstance(w,tk.Toplevel):w.destroy()
    app.apply_document(example('Trainable rotation'));ready();check('active_name_updates',app.title.get()=='Trainable rotation');check('all_outputs_readable',len(app.output_table.get_children())==1)
    app.session.run();app.run();check('run_at_endpoint_not_stuck',not app.running)
    app.step();check('step_at_endpoint_not_stuck',not app.pending_step)
    beats=[]
    def beat():
        beats.append(time.monotonic())
        if not app.closed:root.after(10,beat)
    root.after(10,beat)
    with tempfile.TemporaryDirectory() as tmp:
        # Exercise the real exporter with a deterministic slow-output wrapper.
        export=app.session.export
        def slow(*args,**kwargs):time.sleep(.2);return export(*args,**kwargs)
        app.session.export=slow;app.begin_export(Path(tmp)/'record.json');app.run();check('no_run_during_export',not app.running);ready()
        check('export_worker_responsive',len(beats)>=5 and (Path(tmp)/'record.csv').is_file())
    print(json.dumps(dict(passed=True,checks=checks),indent=2))
finally:app.close()
