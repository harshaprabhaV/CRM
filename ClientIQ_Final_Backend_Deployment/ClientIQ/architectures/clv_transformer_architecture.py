class ClientIQCLVTransformer(nn.Module):
    def __init__(
        self,
        num_tokens=12,
        d_model=64,
        num_heads=4,
        num_layers=2,
        dropout=0.20
    ):
        super().__init__()

        self.feature_projection = nn.Linear(1, d_model)

        self.position_embedding = nn.Parameter(
            torch.randn(1, num_tokens, d_model) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            norm_first=False
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.regressor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.feature_projection(x)
        x = x + self.position_embedding
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.regressor(x).squeeze(1)


