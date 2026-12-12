class ClientIQFeatureTransformer(nn.Module):
    def __init__(self, num_features, d_model=64, num_heads=4):
        super().__init__()

        self.feature_projection = nn.Linear(1, d_model)
        self.position_embedding = nn.Parameter(
            torch.randn(1, num_features, d_model) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=0.20,
            batch_first=True,
            norm_first=False
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.feature_projection(x)
        x = x + self.position_embedding
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.classifier(x).squeeze(1)


