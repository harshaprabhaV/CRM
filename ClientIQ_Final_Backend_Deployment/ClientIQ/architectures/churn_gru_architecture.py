class ClientIQChurnGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=INPUT_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT
        )

        self.norm = nn.LayerNorm(HIDDEN_DIM)

        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1)
        )

    def forward(self, x, mask):

        output, _ = self.gru(x)

        representation = masked_mean_pool(output, mask)

        representation = self.norm(representation)

        return self.classifier(representation).squeeze(-1)

