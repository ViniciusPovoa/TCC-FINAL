import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    ConfusionMatrixDisplay,
    auc
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def carregar_dataset(caminho):
    """Carrega CSV separado por ; (padrão do seu arquivo)."""
    try:
        #df = pd.read_csv(caminho, sep=";", low_memory=False, encoding="utf-8")
        df = pd.read_csv(caminho, sep=",", low_memory=False)
        print(f"Dataset carregado: {df.shape}")
        return df
    except UnicodeDecodeError:
        # fallback comum no Windows/Excel
        df = pd.read_csv(caminho, sep=";", low_memory=False, encoding="latin1")
        print(f"Dataset carregado: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"\nERRO: Arquivo não encontrado no caminho: {caminho}")
        return None


def preprocessar_comum(df):
    df.columns = df.columns.str.strip()

    # acha Label ignorando maiúsc/minúsc
    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        raise ValueError(f"Coluna 'Label' não encontrada. Colunas disponíveis: {df.columns.tolist()}")

    df[label_col] = (
        df[label_col].astype(str).str.strip().str.lower()
        .replace({"benign": "benigno"})
    )
    df[label_col] = df[label_col].apply(lambda x: "benigno" if x == "benigno" else "malicioso")

    X = df.drop(columns=[label_col])
    y = df[label_col]
    return X, y





def preparar_dados_ae(X, y):
    """
    Prepara dados para o Autoencoder:
    Treino = Apenas Benigno. Teste = Completo.
    OBS: Assume que X JÁ está normalizado/padronizado.
    """
    print("\n--- Preparação para Autoencoder (Detecção de Anomalias) ---")

    X_np = X.to_numpy(dtype=np.float32)

    X_train_ae = X_np[y == "benigno"]

    X_test_ae = X_np
    y_ae = y.values

    print(f"Treino (Apenas Benigno): {X_train_ae.shape} / Teste (Completo): {X_test_ae.shape}")
    return X_train_ae, X_test_ae, y_ae



def criar_autoencoder(dim):
    """Cria a arquitetura do Autoencoder."""
    entrada = Input(shape=(dim,))

    # Encoder
    e = Dense(int(dim * 0.75), activation='relu')(entrada)
    e = BatchNormalization()(e)
    e = Dropout(0.2)(e)
    e = Dense(int(dim * 0.50), activation='relu')(e)
    e = BatchNormalization()(e)
    e = Dropout(0.2)(e)
    codigo = Dense(int(dim * 0.25), activation='relu')(e)

    d = Dense(int(dim * 0.50), activation='relu')(codigo)
    d = BatchNormalization()(d)
    d = Dropout(0.2)(d)
    d = Dense(int(dim * 0.75), activation='relu')(d)
    saida = Dense(dim, activation='linear')(d)  

    model = Model(entrada, saida)
    model.compile(optimizer=Adam(1e-3), loss='mse')
    return model


def treinar_autoencoder(X_train):
    """Treina o Autoencoder apenas com dados benignos."""
    modelo = criar_autoencoder(X_train.shape[1])

    es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    print("\nIniciando Treinamento do Autoencoder...")
    modelo.fit(
        X_train, X_train,
        epochs=100,
        batch_size=128,
        validation_split=0.1,
        verbose=0,
        callbacks=[es]
    )

    print("Treinamento concluído.")
    return modelo


def plotar_resultados_ae(y_true, y_pred, fpr, tpr, thr, threshold, youden_idx=None):
    """Gera plots da Matriz de Confusão e Curva ROC para o AE."""
    print("\nPlotando Resultados do Autoencoder...")

    cm = confusion_matrix(y_true, y_pred, labels=["benigno", "malicioso"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benigno", "Malicioso"])

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax[0])
    ax[0].set_title('AE - Matriz de Confusão')

    # Curva ROC
    roc_auc = auc(fpr, tpr)

    ax[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (AUC = {roc_auc:.4f})')
    ax[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Classificador Aleatório')

    if youden_idx is None:
        idx_threshold = int(np.argmin(np.abs(thr - threshold)))
    else:
        idx_threshold = int(youden_idx)

    ax[1].plot(
        fpr[idx_threshold], tpr[idx_threshold], 'ro',
        label=f'Threshold Ótimo ({threshold:.4f})', markersize=8
    )

    ax[1].set_xlabel('Taxa de Falsos Positivos (FPR)')
    ax[1].set_ylabel('Taxa de Verdadeiros Positivos (TPR) - Recall')
    ax[1].set_title('AE - Curva ROC')
    ax[1].legend(loc="lower right")

    plt.tight_layout()
    plt.show()


def avaliar_autoencoder(modelo, X_test, y_true):
    """Avalia o AE calculando o erro de reconstrução e determinando o threshold."""
    X_pred = modelo.predict(X_test, verbose=0)

    erros = np.mean(np.square(X_test - X_pred), axis=1)

    y_true_bin = [1 if x == "malicioso" else 0 for x in y_true]

    fpr, tpr, thr = roc_curve(y_true_bin, erros)
    youden = tpr - fpr
    youden_idx = int(np.argmax(youden))
    threshold = thr[youden_idx]

    print(f"\nThreshold encontrado: {threshold:.6f}")

    y_pred = np.where(erros > threshold, "malicioso", "benigno")

    print("\n===== AE - Relatório de Classificação =====")
    print(classification_report(y_true, y_pred))

    plotar_resultados_ae(y_true, y_pred, fpr, tpr, thr, threshold, youden_idx=youden_idx)

    return erros, threshold, y_pred



def explicar_autoencoder_shap_waterfall(
    modelo_ae,
    X_train_ae,
    X_test_ae,
    feature_names,
    sample_index=None,
    sample_strategy="max_error",   # "max_error" ou "random" //pega a amostra com maior erro
    background_size=200,
    nsamples=200,
    max_display=15,
    seed=42
):
    """
    Shap

    """

    rng = np.random.default_rng(seed)
    def ae_anomaly_score(X):
        X_pred = modelo_ae.predict(X, verbose=0)
        erros = np.mean(np.square(X - X_pred), axis=1)
        return erros

    if len(X_train_ae) == 0:
        raise ValueError("X_train_ae está vazio. Ele deve conter amostras benignas para o background do SHAP.")

    bg_n = min(background_size, len(X_train_ae))
    bg_idx = rng.choice(len(X_train_ae), size=bg_n, replace=False)
    background = X_train_ae[bg_idx]

    explainer = shap.KernelExplainer(ae_anomaly_score, background)

    if sample_index is None:
        scores = ae_anomaly_score(X_test_ae)
        if sample_strategy == "max_error":
            sample_index = int(np.argmax(scores))
        elif sample_strategy == "random":
            sample_index = int(rng.integers(0, len(X_test_ae)))
        else:
            raise ValueError("sample_strategy inválida. Use 'max_error' ou 'random'.")

    x = X_test_ae[sample_index:sample_index + 1]

    shap_values = explainer.shap_values(x, nsamples=nsamples)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    base_value = explainer.expected_value
    if isinstance(base_value, (np.ndarray, list)):
        base_value = float(np.array(base_value).reshape(-1)[0])

    exp = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=x[0],
        feature_names=feature_names
    )

    print("\nGerando SHAP Summary Plot...")

    shap_values_all = explainer.shap_values(X_test_ae[:500], nsamples=nsamples)

    shap.summary_plot(
        shap_values_all,
        X_test_ae[:500],
        feature_names=feature_names,
        plot_type="dot"
    )

    # 7) Logs úteis
    final_score = float(ae_anomaly_score(x)[0])
    print("\n--- SHAP (AE) - WATERFALL ---")
    print(f"Amostra explicada (index): {sample_index}")
    print(f"Score final (erro de reconstrução MSE): {final_score:.6f}")
    print(f"Base value (score esperado no background): {base_value:.6f}")

    return sample_index, final_score



def preparar_dados_dt(X, y):
    """
    Prepara dados para a Árvore de Decisão:
    Codifica rótulos para numérico (0/1).
    """
    print("\n--- Preparação para Árvore de Decisão (Classificação) ---")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    feature_names = X.columns.tolist()
    class_names = le.classes_

    print(f"Features (X) e Rótulos (y) codificados para DT: {X.shape}")
    return X, y_encoded, feature_names, class_names


def avaliar_dt_completo(X, y, feature_names, class_names):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("\nTreinando Árvore de Decisão com max_depth=5 para evitar overfitting...")
    modelo_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    modelo_dt.fit(X_train, y_train)

    y_pred = modelo_dt.predict(X_test)
    y_prob = modelo_dt.predict_proba(X_test)[:, 1]

    print("\n===== DT - Relatório de Classificação =====")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    print("\n===== DT - Matriz de Confusão =====")
    print(cm)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    print(f"\nAUC: {roc_auc:.4f}")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax[0])
    ax[0].set_title("DT - Matriz de Confusão")

    ax[1].plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.4f})")
    ax[1].plot([0, 1], [0, 1], linestyle="--")
    ax[1].set_title("DT - Curva ROC")
    ax[1].legend()
    plt.tight_layout()
    plt.show()

    return modelo_dt


def avaliar_dt_kfold(X, y):
    """
    Avalia a Árvore de Decisão usando 5-fold Stratified Cross-Validation.
    """
    print("\nIniciando Cross-Validation (K-fold=5) com Árvore de Decisão...")

    modelo_dt = DecisionTreeClassifier(random_state=42)

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(modelo_dt, X, y, cv=kf, scoring='accuracy', verbose=0)

    print("\n--- DT - Resultados do K-fold (5) ---")
    print(f"Scores de Acurácia por Fold: {scores}")
    print(f"Acurácia Média: {scores.mean():.4f}")
    print(f"Desvio Padrão: {scores.std():.4f}")

    return modelo_dt


def exportar_arvore(X, y, feature_names, class_names):
    """
    Treina uma única Árvore de Decisão (em um subconjunto) e plota o resultado.
    """
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    modelo_final = DecisionTreeClassifier(max_depth=5, random_state=42)
    modelo_final.fit(X_train, y_train)

    print("\nDT - Exportando Árvore de Decisão (Plotagem) - Max Depth 5...")

    plt.figure(figsize=(25, 15))
    plot_tree(
        modelo_final,
        feature_names=feature_names,
        class_names=class_names.tolist(),
        filled=True,
        rounded=True,
        fontsize=10,
        max_depth=5
    )
    plt.title("Árvore de Decisão Treinada (Max Depth=5 para Visualização)", fontsize=18)
    plt.show()

    print("Plotagem da Árvore de Decisão concluída.")



def main():

    caminho_dataset = "cic_ddos2019_finalizado_com_label.csv"
    #caminho_dataset = "dados_arvore_tst2.csv"

    df = carregar_dataset(caminho_dataset)

    if df is None:
        return

    X_raw, y_raw = preprocessar_comum(df.copy())  

    print("\n========================================================")
    print("EXECUTANDO MODELO 1: AUTOENCODER (DETECÇÃO DE ANOMALIAS)")
    print("========================================================")

    X_train_ae, X_test_ae, y_ae = preparar_dados_ae(X_raw.copy(), y_raw.copy())

    modelo_ae = treinar_autoencoder(X_train_ae)

    erros, threshold, y_pred_ae = avaliar_autoencoder(modelo_ae, X_test_ae, y_ae)

    feature_names_ae = X_raw.columns.tolist()

    #explicar_autoencoder_shap_waterfall(
    ##    modelo_ae=modelo_ae,
      ##  X_train_ae=X_train_ae,
      ##  X_test_ae=X_test_ae,
        ##feature_names=feature_names_ae,
        ##sample_strategy="max_error",  
        ##background_size=200,
        ##nsamples=200,
        ##max_display=15
    #)


    print("\n\n========================================================")
    print("EXECUTANDO MODELO 2: ÁRVORE DE DECISÃO (CLASSIFICAÇÃO DT)")
    print("========================================================")

    X_dt, y_dt_encoded, feature_names, class_names = preparar_dados_dt(X_raw.copy(), y_raw.copy())

    avaliar_dt_kfold(X_dt, y_dt_encoded)

    modelo_dt = avaliar_dt_completo(
        X_dt,
        y_dt_encoded,
        feature_names,
        class_names
    )

    exportar_arvore(X_dt, y_dt_encoded, feature_names, class_names)


if __name__ == "__main__":
    main()
