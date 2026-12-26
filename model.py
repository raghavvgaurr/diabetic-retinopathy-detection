"""Model, preprocessing and Grad-CAM shared by train.py and app.py."""
import torch
import torch.nn.functional as F
from torchvision import models, transforms

# Order is the clinical severity grade, 0 to 4.
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
FOLDERS = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
REFERABLE = 2  # grade 2 (Moderate) and above
LOW_CONFIDENCE = 0.60  # below this the app asks for a doctor's review instead of trusting the grade

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(pretrained=False):
    model = models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(CLASSES))
    return model


def load_model(path):
    model = build_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.eval()


def predict_with_cam(model, image):
    """Return (probabilities, heatmap) for a PIL image. Heatmap is 224x224 in 0..1."""
    x = preprocess(image.convert("RGB")).unsqueeze(0)
    maps = F.relu(model.features(x))
    logits = model.classifier(maps.mean(dim=(2, 3)))
    grads = torch.autograd.grad(logits[0, logits.argmax()], maps)[0]
    cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * maps).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp(min=1e-8)
    return logits.softmax(1)[0].detach().numpy(), cam.detach().numpy()
