import torch
from torch.utils.data import Subset, DataLoader
import numpy as np
from tqdm import tqdm

g = torch.Generator().manual_seed(0)
# Ajuste les tailles si ton dataset d'entraînement/test est plus petit que 5000/1000
train_idx = torch.randperm(len(trainset), generator=g)[:min(5000, len(trainset))]
test_idx  = torch.randperm(len(testset),  generator=g)[:min(1000, len(testset))]

train_loader = DataLoader(Subset(trainset, train_idx.tolist()), batch_size=32, shuffle=False)
test_loader  = DataLoader(Subset(testset,  test_idx.tolist()),  batch_size=32, shuffle=False)

@torch.no_grad()
def extract_text_embeddings(loader, model, tokenizer, device, max_length=128):
    """Return X of shape (N, hidden_size) et y de shape (N,) pour du texte."""
    model.eval()
    all_feats, all_labels = [], []
    
    for texts, labels in tqdm(loader, desc="embedding text"):
        # 1. Tokenisation du batch de textes à la volée
        encoded = tokenizer(
            list(texts), 
            padding=True, 
            truncation=True, 
            max_length=max_length, 
            return_tensors="pt"
        ).to(device)
        
        # 2. Passage à travers le modèle RoBERTa
        outputs = model(**encoded)
        
        # 3. Extraction du token [CLS] (index 0 de la séquence) -> shape (batch_size, 768)
        # On le ramène sur le CPU (.cpu()) pour libérer la VRAM
        feats = outputs.last_hidden_state[:, 0, :].cpu()

        all_feats.append(feats)
        all_labels.append(labels)
        
    return torch.cat(all_feats).numpy(), torch.cat(all_labels).numpy()

# Exécution de l'extraction sur l'entraînement et le test
X_train, y_train = extract_text_embeddings(train_loader, model, tokenizer, device)
X_test,  y_test  = extract_text_embeddings(test_loader,  model, tokenizer, device)

print("Dimensions des embeddings :", X_train.shape, X_test.shape)  # Ex: (5000, 768) (1000, 768)

# Sauvegarde au format .npz pour ton classifieur (sklearn)
np.savez_compressed("opp115_roberta_embeddings.npz",
                    X_train=X_train, y_train=y_train,
                    X_test=X_test, y_test=y_test)
