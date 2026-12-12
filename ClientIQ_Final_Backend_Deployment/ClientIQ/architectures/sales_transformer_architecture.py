class ClientIQSalesTransformer(nn.Module):

    def __init__(
        self,
        input_size,
        d_model=24,
        num_heads=4,
        num_layers=1,
        dropout=0.2
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_size,
            d_model
        )

        self.positional_encoding = SalesPositionalEncoding(
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=48,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.regressor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1)
        )

    def forward(self, x):

        x = self.input_projection(x)
        x = self.positional_encoding(x)

        x = self.transformer(x)

        # Use the final time-step representation
        x = x[:, -1, :]

        return self.regressor(x).squeeze(-1)


