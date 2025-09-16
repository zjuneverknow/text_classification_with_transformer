from data import *
import torch
from model import Transformer, Tokenizer
from data import TextClassificationDataset
from torch.utils.data import DataLoader, random_split
from train import Trainer
def load_data():
    texts, labels = create_sample_data(num_samples=20000)
    for i in range(5):
        print(texts[i]," ",labels[i])
    tokenizer = Tokenizer()
    tokenizer.build_vocab(texts)
    dataset = TextClassificationDataset(texts, labels, tokenizer)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    batch_size = 32

    # 创建训练集和测试集的DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, tokenizer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer()
    train_loader, val_loader, tokenizer = load_data()
    model = Transformer(
        vocab_size=len(tokenizer.word_to_id),
        d_model = 128,
        num_heads = 8,
        num_layers= 4,
        d_ff = 256,
        max_len = 5000,
        num_classes = 2,
        dropout=0.1
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        save_dir="checkpoints"
    )

    # 开始训练
    print("\n🎯 开始训练...")
    trainer.train(num_epochs=10, save_best=True)

    # 绘制训练历史
    print("\n📈 绘制训练历史...")
    trainer.plot_training_history(save_path="training_history.png")

    # 加载最佳模型进行评估
    print("\n🧪 评估模型...")
    trainer.load_model("best_model.pth")





if __name__ == "__main__":
    main()