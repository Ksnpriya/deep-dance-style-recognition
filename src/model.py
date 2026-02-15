from keras.models import Sequential
from keras.layers import Dense, Dropout, Input

def create_model(input_shape, num_classes):
    """
    Creates and compiles a Dense Neural Network for static pose classification.
    """
    model = Sequential()
    
    model.add(Input(shape=input_shape))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    
    model.add(Dense(32, activation='relu'))
    
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
