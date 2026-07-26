import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from train_lstm import TrajectoryDataset, FEATURES_PER_FRAME

class Seq2SeqEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        _, (h, c) = self.lstm(x)
        return h, c


class Seq2SeqDecoder(nn.Module):
    def __init__(self, output_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(output_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, y_prev, h, c):
        # y_prev: (batch, 1, output_dim)
        out, (h, c) = self.lstm(y_prev, (h, c))
        pred = self.fc(out)  # (batch, 1, output_dim)
        return pred, h, c


class TrajectorySeq2Seq(nn.Module):
    def __init__(self, input_dim=113, hidden_dim=128, pred_len=10, output_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.output_dim = output_dim
        self.encoder = Seq2SeqEncoder(input_dim, hidden_dim)
        self.decoder = Seq2SeqDecoder(output_dim, hidden_dim)

    def forward(self, x, target=None):
        h, c = self.encoder(x)
        batch_size = x.size(0)
        # Start decoder input as zeros (no "previous" real point at the boundary)
        decoder_input = torch.zeros(batch_size, 1, self.output_dim, device=x.device)

        outputs = []
        for t in range(self.pred_len):
            pred, h, c = self.decoder(decoder_input, h, c)
            outputs.append(pred)
            # Teacher forcing during training if target given, else use own prediction
            if target is not None:
                decoder_input = target[:, t:t+1, :]
            else:
                decoder_input = pred

        return torch.cat(outputs, dim=1)  # (batch, pred_len, output_dim)


if __name__ == "__main__":
    INPUT_LEN, PRED_LEN, BATCH_SIZE, EPOCHS, LR = 20, 10, 8, 20, 1e-3

    dataset = TrajectoryDataset("merged_dataset.json", input_len=INPUT_LEN, pred_len=PRED_LEN)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TrajectorySeq2Seq(input_dim=FEATURES_PER_FRAME, pred_len=PRED_LEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            pred = model(x, target=y)  # teacher forcing during training
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x, target=None)  # no teacher forcing at eval
                val_loss += criterion(pred, y).item()

        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {total_loss/len(train_loader):.6f} - Val Loss: {val_loss/len(val_loader):.6f}")

    torch.save(model.state_dict(), "trajectory_seq2seq.pt")
    print("Saved trained model to trajectory_seq2seq.pt")