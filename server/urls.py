# server/urls.py
from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include("chatbot.urls")),  # 👈 /api/chat/ 으로 들어오게
]
