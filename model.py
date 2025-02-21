import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class L2Norm(nn.Module):
    def __init__(self, dim=1):
        super(L2Norm, self).__init__()
        self.dim = dim

    def forward(self, x):
        return nn.functional.normalize(x, p=2, dim=self.dim)
    
# Define model
class SimpleAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
         
        # Building an linear encoder with Linear
        # layer followed by Relu activation function
        # 784 ==> 9
        self.encoder = torch.nn.Sequential(
            nn.Flatten(),
            torch.nn.Linear(3072, 4096),
            nn.BatchNorm1d(4096),
            torch.nn.GELU(),
            nn.Dropout(0.2),
            torch.nn.Linear(4096, 2048),
            torch.nn.GELU(),
            nn.Dropout(0.2),
            torch.nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            torch.nn.GELU(),
            nn.Dropout(0.2),
            torch.nn.Linear(1024, 512),
            torch.nn.GELU(),
            nn.Dropout(0.2),
            torch.nn.Linear(512, 256),
            torch.nn.GELU(),
            torch.nn.Linear(256, 128),
            torch.nn.GELU(),
            L2Norm(dim=1)  
        )
         
        # Building an linear decoder with Linear
        # layer followed by Relu activation function
        # The Sigmoid activation function
        # outputs the value between 0 and 1
        # 9 ==> 784
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(128, 256),
            torch.nn.GELU(),
            
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
            
            nn.Dropout(0.2),
            torch.nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),  # Batch normalization after linear layer
            torch.nn.GELU(),
            
            nn.Dropout(0.2),
            torch.nn.Linear(1024, 2048),
            torch.nn.GELU(),
            
            nn.Dropout(0.2),
            torch.nn.Linear(2048, 3072),
            torch.nn.GELU(),
            torch.nn.Linear(3072, 3072),
            
        )
 
 
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        decoded = decoded.view(-1, 8, 384)
        return decoded





class Encoder(nn.Module):
    def __init__(self, seq_len, n_features, embedding_dim=128):
        super(Encoder, self).__init__()
        self.seq_len, self.n_features = seq_len, n_features
        self.embedding_dim = embedding_dim
        self.hidden_dim = 2 * embedding_dim
        self.rnn1 = nn.LSTM(
            input_size=n_features,
            hidden_size=self.hidden_dim,
            num_layers=4,
            batch_first=True
        )
        self.rnn2 = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=embedding_dim,
            num_layers=1,
            batch_first=True
        )
        self.pre_pooling_transform = nn.Sequential(
            nn.Linear(embedding_dim, 2*embedding_dim),
            nn.ReLU(),
            nn.Linear(2*embedding_dim, embedding_dim),
            nn.ReLU()
        )
        self.post_pooling_transform = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU()
        )
        self.norm = L2Norm(dim=1)  # Normalization layer

    def forward(self, x):
        x, (_, _) = self.rnn1(x)
        x, (hidden_n, _) = self.rnn2(x)
        # Apply pre-pooling transformation to the hidden states
        # x = self.pre_pooling_transform(x)
        # # Perform sum pooling across the sequence length
        # x = x.sum(dim=1)
        # # Apply post-pooling transformation
        # x = self.post_pooling_transform(x)
        # Normalize the output
        x = self.norm(hidden_n[-1])
        return x

class Decoder(nn.Module):
  def __init__(self, seq_len, input_dim=128, n_features=1):
    super(Decoder, self).__init__()
    self.seq_len, self.input_dim = seq_len, input_dim
    self.hidden_dim, self.n_features = 2 * input_dim, n_features
    self.rnn1 = nn.LSTM(
      input_size=input_dim,
      hidden_size=input_dim,
      num_layers=2,
      batch_first=True
    )
    self.rnn2 = nn.LSTM(
      input_size=input_dim,
      hidden_size=self.hidden_dim,
      num_layers=1,
      batch_first=True
    )
    self.output_layer = nn.Linear(self.hidden_dim, n_features)
  def forward(self, x):
    x = x.unsqueeze(1).repeat(1, self.seq_len, 1)
    x, (hidden_n, cell_n) = self.rnn1(x)
    x, (hidden_n, cell_n) = self.rnn2(x)
    x = self.output_layer(x)
    return x

class RecurrentAutoencoder(nn.Module):
  def __init__(self, seq_len, n_features, embedding_dim=64):
    super(RecurrentAutoencoder, self).__init__()
    self.encoder = Encoder(seq_len, n_features, embedding_dim)
    self.decoder = Decoder(seq_len, embedding_dim, n_features)
  def forward(self, x):
    x = self.encoder(x)
    x = self.decoder(x)
    return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads, dim_feedforward, num_layers, dropout=0.1):
        super(TransformerEncoder, self).__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.pre_pooling_transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

        # Adjusted to output 256 instead of 128
        self.post_pooling_transform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 128),  # Output dimension increased to 256
            nn.GELU()
        )

    def forward(self, src):
        output = self.transformer_encoder(src)
        output = self.pre_pooling_transform(output)
        output = output.sum(dim=1)  # sum pooling
        output = self.post_pooling_transform(output)
        output = output / output.norm(dim=1, keepdim=True)
        return output
    
class LSTMDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, seq_length, num_layers=2):
        super(LSTMDecoder, self).__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size=input_dim,  # Adjusted to match the new encoder output size
                            hidden_size=hidden_dim, 
                            num_layers=num_layers,
                            batch_first=True)

        self.linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.unsqueeze(1).repeat(1, self.seq_length, 1)
        lstm_out, _ = self.lstm(x)
        output = self.linear(lstm_out)
        return output

class TransformerAutoencoder(nn.Module):
    def __init__(self, embed_dim, num_heads, dim_feedforward, num_layers, seq_length, dropout=0.1):
        super(TransformerAutoencoder, self).__init__()
        self.encoder = TransformerEncoder(embed_dim, num_heads, dim_feedforward, num_layers, dropout)
        self.decoder = LSTMDecoder(128, 512, embed_dim, seq_length)  # Adjusted input_dim to 256

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


