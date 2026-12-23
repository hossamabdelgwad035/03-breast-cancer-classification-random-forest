import streamlit as st, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
st.title("Breast Cancer Diagnosis (Random Forest)")
d = load_breast_cancer(as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, random_state=0)
n = st.sidebar.slider("Trees", 10, 300, 100)
m = RandomForestClassifier(n_estimators=n, random_state=0).fit(Xtr, ytr)
pr = m.predict(Xte)
st.metric("Test accuracy", round(m.score(Xte, yte), 3))
st.dataframe(pd.DataFrame(confusion_matrix(yte, pr), index=d.target_names, columns=d.target_names))
st.bar_chart(pd.Series(m.feature_importances_, index=d.data.columns).nlargest(10))
i = st.number_input("Test sample", 0, len(Xte) - 1, 0)
st.write("Prediction:", d.target_names[m.predict(Xte.iloc[[i]])[0]], "| Actual:", d.target_names[yte.iloc[i]])
