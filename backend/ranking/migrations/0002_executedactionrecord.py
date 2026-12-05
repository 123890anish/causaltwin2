from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("ranking", "0001_initial"),
    ]

    operations = [
        migrations.CreateModel(
            name="ExecutedActionRecord",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("user", models.ForeignKey(blank=True, null=True, on_delete=models.CASCADE, related_name="executed_actions", to=settings.AUTH_USER_MODEL)),
                ("session", models.ForeignKey(blank=True, null=True, on_delete=models.CASCADE, related_name="executed_actions", to="chat.ChatSession")),
                ("service", models.CharField(db_index=True, max_length=64)),
                ("action_id", models.CharField(max_length=128)),
                ("action_type", models.CharField(max_length=64)),
                ("executed_at", models.DateTimeField(db_index=True)),
                ("approved_by", models.CharField(blank=True, max_length=64)),
                ("source", models.CharField(default="authorized_execution", max_length=64)),
                ("idempotency_key", models.CharField(max_length=128, unique=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["-executed_at", "-id"]},
        ),
    ]
