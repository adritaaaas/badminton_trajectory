import numpy as np
import torch
from torch.utils.data import DataLoader
from train_lstm import TrajectoryDataset, TrajectoryLSTM, FEATURES_PER_FRAME
from train_gru import TrajectoryGRU
from train_transformer import TrajectoryTransformer
from train_seq2seq import TrajectorySeq2Seq

INPUT_LEN, PRED_LEN = 20, 10
dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
_, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

def evaluate(model, name, is_seq2seq=False):
    model.eval()
    all_ade, all_fde = [], []
    with torch.no_grad():
        for x, y in val_loader:
            pred = model(x, target=None) if is_seq2seq else model(x)
            pred_px = pred.clone(); pred_px[:,:,0]*=1280; pred_px[:,:,1]*=720
            y_px = y.clone(); y_px[:,:,0]*=1280; y_px[:,:,1]*=720
            dist = torch.sqrt(((pred_px - y_px)**2).sum(dim=2))
            all_ade.extend(dist.mean(dim=1).tolist())
            all_fde.extend(dist[:,-1].tolist())
    print(f"{name}: ADE={np.mean(all_ade):.2f}px, FDE={np.mean(all_fde):.2f}px")

lstm = TrajectoryLSTM(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
lstm.load_state_dict(torch.load("trajectory_lstm.pt", map_location="cpu"))
evaluate(lstm, "LSTM")

gru = TrajectoryGRU(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
gru.load_state_dict(torch.load("trajectory_gru.pt", map_location="cpu"))
evaluate(gru, "GRU")

transformer = TrajectoryTransformer(input_dim=FEATURES_PER_FRAME, pred_len=PRED_LEN)
transformer.load_state_dict(torch.load("trajectory_transformer.pt", map_location="cpu"))
evaluate(transformer, "Transformer")

seq2seq = TrajectorySeq2Seq(input_dim=FEATURES_PER_FRAME, hidden_dim=128, pred_len=PRED_LEN)
seq2seq.load_state_dict(torch.load("trajectory_seq2seq.pt", map_location="cpu"))
evaluate(seq2seq, "Seq2Seq", is_seq2seq=True)