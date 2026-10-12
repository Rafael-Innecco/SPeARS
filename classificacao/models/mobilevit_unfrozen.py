"""MobileViTV2 with the last encoder stages unfrozen and a new classification head."""

from models.mobilevit import MobileVit

UNFROZEN_STAGES = 1


class MobileVitUnfrozen(MobileVit):
    def __init__(self, num_classes=2, classifier_dropout_prob=0.1):
        super().__init__(num_classes, classifier_dropout_prob)

        for stage in self.model.mobilevitv2.encoder.layer[-UNFROZEN_STAGES:]:
            for param in stage.parameters():
                param.requires_grad = True
