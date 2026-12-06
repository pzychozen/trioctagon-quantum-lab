"""Public optional Research API. NumPy + standard library; no GUI import."""
from lab.research_sequences import dataset,import_csv,run_sequences,export_result
from lab.research_learning import train_readout,save_readout,load_readout,evaluate_readout
from lab.research_comparison import variant,candidate_grid,compare_architectures
from lab.research_branch import make_branch,verify_branch
from lab.replay import verify_record,record_session
