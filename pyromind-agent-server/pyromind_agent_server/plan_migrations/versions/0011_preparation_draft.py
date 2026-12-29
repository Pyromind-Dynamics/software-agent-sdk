"""Keep the working source separate from the reviewed execution plan."""

import sqlalchemy as sa
from alembic import op


revision = "0011_preparation_draft"
down_revision = "0010_project_name"
branch_labels = depends_on = None


def upgrade():
    columns = sa.inspect(op.get_bind()).get_columns("experiment_preparations")
    if not any(column["name"] == "working_draft" for column in columns):
        op.add_column(
            "experiment_preparations",
            sa.Column("working_draft", sa.JSON(none_as_null=True), nullable=True),
        )


def downgrade():
    op.drop_column("experiment_preparations", "working_draft")
