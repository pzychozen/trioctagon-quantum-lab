"""Full experiment export and shared-state inspection on the existing QK22 UI."""
import copy
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from .ui22 import InformationLab
from .experiment import compare_teleportation, export_full, display_module
from .view import MUTED, TEAL


class ObservationLab(InformationLab):
    def __init__(self, root):
        self.branch_job=None; self.branch_result=None
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — QK22 Experiment Observer')
        for title in ('Shared state', 'Branches'):
            self.pages[title]=ttk.Frame(self.tabs,padding=10); self.tabs.add(self.pages[title],text=title)
        # Reuse the existing editor verbatim in a tab, so larger observation
        # tables cannot push the editing controls below the Windows viewport.
        self.pages['Circuit']=ttk.Frame(self.tabs,padding=10);self.tabs.add(self.pages['Circuit'],text='Circuit')
        editor=self.circuit_tree.master.master;editor.pack_forget();editor.pack(in_=self.pages['Circuit'],fill='both',expand=True)
        self.build_shared(); self.build_branches()
        toolbar=self.pages['History'].winfo_children()[0]
        self.full_export_button=ttk.Button(toolbar,text='Export Full Experiment…',command=self.export_experiment)
        self.full_export_button.pack(side='right',padx=6)
        self.root.after(35,self.poll_branches)
        self.status.set('QK22 Observer • Full JSON + CSV • Pairwise states • All four teleportation branches')

    def build_shared(self):
        p=self.pages['Shared state']; row=ttk.Frame(p); row.pack(fill='x')
        ttk.Label(row,text='Information shared between modules',font=('Segoe UI',15,'bold')).pack(side='left')
        self.pair_choice=tk.StringVar(value='0,1')
        self.pair_selector=ttk.Combobox(row,textvariable=self.pair_choice,values=('0,1','0,2','1,2'),state='readonly',width=6)
        self.pair_selector.pack(side='right'); self.pair_selector.bind('<<ComboboxSelected>>',lambda e:self.draw_shared())
        self.shared_note=tk.StringVar(); ttk.Label(p,textvariable=self.shared_note,foreground=TEAL,wraplength=1020).pack(anchor='w',pady=7)
        self.correlation_table=self.table(p,('Pauli pair','Expectation ⟨AB⟩','Connected ⟨AB⟩−⟨A⟩⟨B⟩'),9)
        self.pair_density=tk.StringVar(); ttk.Label(p,textvariable=self.pair_density,font=('Consolas',10),foreground=MUTED).pack(anchor='w',pady=6)
        ttk.Label(p,text='Values belong to the currently viewed measurement branch. Use History to move through its recorded operations. Branches shows probability-weighted unconditional states. Pauli operators are zero on erasure; the logical matrix retains its code mass.',foreground=MUTED,wraplength=1020).pack(anchor='w')

    def build_branches(self):
        p=self.pages['Branches']; row=ttk.Frame(p); row.pack(fill='x')
        self.branch_compare_button=ttk.Button(row,text='Compare all 4 teleportation branches',command=self.start_branches)
        self.branch_compare_button.pack(side='left')
        ttk.Button(row,text='Export Full Experiment…',command=self.export_experiment).pack(side='right')
        self.branch_note=tk.StringVar(value='Load either teleportation example first. This worker reruns the standard corrected and uncorrected circuits with identical source, auxiliary state, seed and forced outcomes; your live session is unchanged.')
        ttk.Label(p,textvariable=self.branch_note,foreground=MUTED,wraplength=1020).pack(anchor='w',pady=7)
        self.branch_table=self.table(p,('Method / branch','Weight','Q2 P(0)','Q2 P(1)','X','Y','Z','Purity','Source fidelity'),10)
        for column,width in zip(self.branch_table['columns'],(190,75,90,90,75,75,75,95,115)):
            self.branch_table.column(column,width=width,minwidth=50)
        ttk.Label(p,text='Unconditional destination during the common measurement sequence',foreground=TEAL).pack(anchor='w',pady=5)
        self.ensemble_table=self.table(p,('Boundary','Total weight','Q2 X','Q2 Y','Q2 Z','Q2 purity'),3)
        self.ensemble_table.column('Boundary',width=260)
        ttk.Label(p,text='A conditional state uses the measured classical record. Its probability-weighted ensemble discards that record. Corrections act on Q2 using the transmitted bits; earlier changes in conditional Q2 do not change its unconditional local state. Full matrices and every operation are in the JSON.',foreground=MUTED,wraplength=1020).pack(anchor='w',pady=5)

    def invalidate(self):
        super().invalidate(); self.branch_result=None
        if hasattr(self,'branch_table'):
            self.branch_table.delete(*self.branch_table.get_children()); self.ensemble_table.delete(*self.ensemble_table.get_children())
            self.branch_note.set('Settings changed. Run a new matched comparison for this preparation.')

    def render(self):
        super().render(); self.draw_shared()

    def seek(self,index):
        super().seek(index); self.draw_shared()

    def draw_shared(self):
        if not hasattr(self,'correlation_table') or self.snapshot is None:return
        pairs=self.snapshot['pairs']; self.pair_selector.configure(values=tuple(','.join(map(str,p['modules'])) for p in pairs))
        pair=next((p for p in pairs if ','.join(map(str,p['modules']))==self.pair_choice.get()),pairs[0] if pairs else None)
        self.correlation_table.delete(*self.correlation_table.get_children())
        if pair is None:
            self.shared_note.set('Use at least two modules to inspect a shared state.');self.pair_density.set('');return
        self.pair_choice.set(','.join(map(str,pair['modules'])))
        for key,value in pair['correlations'].items():self.correlation_table.insert('','end',values=(key,f'{value:+.8f}',f"{pair['connected'][key]:+.8f}"))
        s=self.snapshot
        self.shared_note.set(f"Operation {s['index']} • Q{pair['modules'][0]} / Q{pair['modules'][1]} • pair code mass {pair['code_mass']:.8f} • branch weight {s['branch_probability']:.6f} • classical record {s['classical']}")
        self.pair_density.set('Logical density matrix, order 00,01,10,11:\n'+'\n'.join('  '.join(f'{z.real:+.4f}{z.imag:+.4f}i' for z in row) for row in pair['logical_density']))

    def draw_transfer(self):
        super().draw_transfer()
        if not hasattr(self,'transfer_canvas') or self.snapshot is None:return
        c=self.transfer_canvas; w=max(c.winfo_width(),600); h=max(c.winfo_height(),150); n=len(self.snapshot['modules'])
        c.delete('erasure_label')
        for q,m in enumerate(self.snapshot['modules']):
            c.create_text((q+.5)*w/n,h-12,text='P(E) '+display_module(m)['p_erasure'],fill=MUTED,tags='erasure_label')
        self.draw_shared()

    def start_branches(self):
        self.pause()
        if self.future or self.extra_job or self.branch_job or self.pending_init:
            self.status.set('Wait for the current operation, then compare branches.');return
        d=copy.deepcopy(self.doc)
        if d.initial!='teleport' or d.noise!='Off':
            self.fail(ValueError('Load a three-module teleportation example first.'));return
        self.branch_job=(self.epoch,self.executor.submit(compare_teleportation,d,self.vars['backend'].get()))
        self.branch_compare_button.configure(state='disabled'); self.branch_note.set('Computing eight matched trajectories in the worker…')
        self.tabs.select(self.pages['Branches'])

    def poll_branches(self):
        if self.closed:return
        if self.branch_job and self.branch_job[1].done():
            epoch,future=self.branch_job;self.branch_job=None;self.branch_compare_button.configure(state='normal')
            try:
                result=future.result()
                if epoch==self.epoch:
                    self.branch_result=result;self.draw_branches();self.status.set('Matched branch comparison complete. Full Experiment includes all eight trajectories and their ensembles.')
            except Exception as exc:
                if epoch==self.epoch:self.fail(exc)
        self.root.after(35,self.poll_branches)

    def draw_branches(self):
        result=self.branch_result
        self.branch_table.delete(*self.branch_table.get_children());self.ensemble_table.delete(*self.ensemble_table.get_children())
        def insert(label,weight,m,fid):
            self.branch_table.insert('','end',values=(label,f'{weight:.5f}',f"{m['p0']:.5f}",f"{m['p1']:.5f}",*(f"{m['bloch'][a]:+.3f}" for a in 'XYZ'),f"{m['purity']:.5f}",f'{fid:.8f}'))
        for name,branches in result['branches'].items():
            for branch,record in branches.items():
                s=record['snapshots'][-1];insert(name+' '+branch,s['branch_probability'],s['modules'][2],s['destination_fidelity'])
            s=result['final_ensembles'][name];insert(name+' ensemble',s['total_weight'],s['modules'][2],s['destination_fidelity'])
        for i,label in ((4,'Before measurements'),(5,'After source measurement'),(6,'After relay measurement')):
            s=result['ensembles']['uncorrected'][i];m=s['modules'][2]
            self.ensemble_table.insert('','end',values=(label,f"{s['total_weight']:.6f}",*(f"{m['bloch'][a]:+.6f}" for a in 'XYZ'),f"{m['purity']:.6f}"))
        settings=result['branches']['corrected']['00']['initial_settings']
        self.branch_note.set(f"{result['backend']} • source θ={settings['input_theta']}π, φ={settings['input_phi']}π • seed {settings['seed']} • {settings['auxiliary']} auxiliary\nMatched common-prefix maximum matrix difference {result['prefix_max_entry_error']:.3e}. Standard teleportation reruns; no live-state changes.")

    def export_experiment_to(self,path):
        if self.future or self.extra_job or self.branch_job or self.pending_init or self.running:
            raise ValueError('Pause and wait for the current operation before exporting a consistent recording.')
        if self.session is None:raise ValueError('Initialize a circuit first.')
        # Always export the complete LIVE history, even when the displayed cursor
        # is on an earlier or alternative noise record. Preserve that selection too.
        return export_full(path,self.session.doc,self.session.history,self.history_runs,self.branch_result,self.record_mode.get())

    def export_experiment(self):
        self.pause()
        if self.future or self.extra_job or self.branch_job or self.pending_init:
            self.status.set('Wait for the current operation, then export the complete recording.');return
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Full experiment + companion CSV','*.json')])
        if not p:return
        csv=Path(p).with_suffix('.csv')
        if csv.exists() and not messagebox.askyesno('Replace companion CSV?',f'Replace {csv.name}?',parent=self.root):return
        try:
            paths=self.export_experiment_to(p);self.status.set('Exported full precision JSON and graphing CSV: '+str(paths[0]))
        except (ValueError,OSError) as exc:self.fail(exc)


def main():
    root=tk.Tk();ObservationLab(root);root.mainloop()
