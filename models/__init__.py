from .mobilenet_v2 import mobilenetv2
from .InceptionV3 import inceptionv3
from .mobilenext import mobilenext
from .resnet import resnet18, resnet50
from .shufflenet_v2 import shufflenet_v2_x1_0
from .efficientnet_v2 import efficientnetv2_s

model_dict = {
    'resnet18': resnet18,
    'resnet50': resnet50,
    'inceptionv3': inceptionv3,
    'InceptionV3': inceptionv3,
    'mobilenext': mobilenext,
    'mobilenetv2': mobilenetv2, 
    'shufflenetv2': shufflenet_v2_x1_0,
    'efficientnetv2':efficientnetv2_s
}

def create_model(model_name, num_classes):   
    return model_dict[model_name](num_classes = num_classes)
