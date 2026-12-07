from pathlib import Path
from schemas import FinalOutputSchema


class JSONExporter:
    def export(
        self,
        result: FinalOutputSchema,
        output_path: str | Path
    ) -> Path:

        path = Path(output_path).expanduser()

        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            result.model_dump_json(indent=4),
            encoding="utf-8"
        )

        return path