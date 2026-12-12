class ClientIQRecommendationGRU(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.20
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=REC_PAD_ID
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

        self.output = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self, input_ids):

        embeddings = self.embedding(input_ids)

        _, hidden = self.gru(embeddings)

        final_hidden = hidden[-1]

        final_hidden = self.dropout(final_hidden)

        logits = self.output(final_hidden)

        return logits


