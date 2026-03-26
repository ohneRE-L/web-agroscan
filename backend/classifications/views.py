import os

from django.conf import settings
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from PIL import Image

from classifications.ml import run_model
from classifications.models import Classification
from classifications.serializers import ClassificationCreateSerializer, ClassificationSerializer


class IsOwnerOrTeamMember(permissions.BasePermission):
    """Allow access if user owns the object OR is a team member."""

    def has_object_permission(self, request, view, obj):
        if obj.owner == request.user:
            return True
        if obj.team and request.user in obj.team.members.all():
            return True
        return False


class ClassificationListCreateView(generics.ListCreateAPIView):
    permission_classes = [permissions.IsAuthenticated]

    def get_serializer_class(self):
        if self.request.method == "POST":
            return ClassificationCreateSerializer
        return ClassificationSerializer

    def get_serializer_context(self):
        return {"request": self.request}

    def get_queryset(self):
        user = self.request.user
        # Collect IDs of all visible classifications
        # 1. User's own
        own_ids = Classification.objects.filter(owner=user).values_list("id", flat=True)
        # 2. Team members' (for each team the user belongs to)
        team_ids = set()
        for team in user.teams.all():
            team_ids.update(
                Classification.objects.filter(team=team).values_list("id", flat=True)
            )
        all_ids = set(own_ids) | team_ids
        return Classification.objects.filter(id__in=all_ids).select_related("owner", "team")

    def create(self, request, *args, **kwargs):
        serializer = ClassificationCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        obj = serializer.save(owner=request.user, status="processing")

        # Run inference
        try:
            original_path = obj.original_image.path

            ext = os.path.splitext(original_path)[1].lower()
            # Для TIFF браузер часто не отображает картинку в <img>.
            # Поэтому при загрузке создаем JPG-превью и сохраняем его в то же поле `original_image`.
            # Инференс при этом выполняем по исходному файлу (TIFF), путь `original_path` сохраняем.
            if ext in [".tif", ".tiff", ".geotiff"]:
                preview_dir = os.path.join(settings.MEDIA_ROOT, "originals")
                os.makedirs(preview_dir, exist_ok=True)
                preview_filename = f"original_{obj.pk}.jpg"
                preview_path = os.path.join(preview_dir, preview_filename)

                img = Image.open(original_path)
                img = img.convert("RGB")
                img.thumbnail((2000, 2000))
                img.save(preview_path, format="JPEG", quality=90)

                obj.original_image = "originals/" + preview_filename
                obj.save(update_fields=["original_image"])

            # Build result path
            result_dir = os.path.join(settings.MEDIA_ROOT, "results")
            os.makedirs(result_dir, exist_ok=True)
            # OEM-Lightweight сохраняет overlay как PNG (с таблицей процентов).
            # Сохраняем всегда в .png, чтобы UI одинаково рендерил результат.
            result_filename = f"result_{obj.pk}.png"
            result_path = os.path.join(result_dir, result_filename)

            run_model(original_path, result_path)

            # Store relative media path
            obj.result_image = "results/" + result_filename
            obj.status = "done"
            obj.save()
        except Exception as e:
            obj.status = "error"
            obj.error_message = str(e)
            obj.save()

        out_serializer = ClassificationSerializer(obj, context={"request": request})
        return Response(out_serializer.data, status=status.HTTP_201_CREATED)


class ClassificationDetailView(generics.RetrieveAPIView):
    queryset = Classification.objects.select_related("owner", "team")
    serializer_class = ClassificationSerializer
    permission_classes = [permissions.IsAuthenticated, IsOwnerOrTeamMember]

    def get_serializer_context(self):
        return {"request": self.request}
