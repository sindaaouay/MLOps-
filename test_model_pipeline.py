from model_pipeline import prepare_data, train_model


def test_prepare_data():
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)


def test_train_model():
    X_train, X_test, y_train, y_test = prepare_data()
    model = train_model(X_train, y_train)
    assert len(model.predict(X_test)) == len(X_test)
