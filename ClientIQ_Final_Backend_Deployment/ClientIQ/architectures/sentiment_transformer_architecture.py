class ClientIQSentimentTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        dropout=0.20,
        padding_idx=0
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx
        )

        self.position_encoding = SentimentPositionalEncoding(
            embedding_dim,
            max_length=MAX_SEQUENCE_LENGTH
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=False
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

        self.padding_idx = padding_idx

    def forward(self, input_ids):
        padding_mask = input_ids.eq(self.padding_idx)

        x = self.embedding(input_ids)

        x = self.position_encoding(x)

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        # Mask padding tokens during mean pooling
        valid_mask = (~padding_mask).unsqueeze(-1)

        x = x * valid_mask

        pooled = x.sum(dim=1) / valid_mask.sum(
            dim=1
        ).clamp(min=1)

        return self.classifier(
            self.dropout(pooled)
        )


