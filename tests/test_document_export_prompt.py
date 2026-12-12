from app.api.local_workspace import PROMPT as WORKSPACE_PROMPT
from app.llm.prompts import build_user_prompt


def test_document_export_explains_actual_frontend_capabilities_without_claiming_disk_write():
    prompt = build_user_prompt('把刚才的整理做成 Word 放桌面', [], '')
    for instructions in (prompt, WORKSPACE_PROMPT):
        assert '保存为文件' in instructions
        assert '完整文档正文' in instructions
        assert '选择位置并保存' in instructions
        assert '不得声称文件已写入磁盘' in instructions
        assert '生成可编辑的文字幻灯片' in instructions
        assert '不支持生成 PPT' not in instructions
        for extension in ('.docx', '.pdf', '.xlsx', '.pptx', '.md'):
            assert f'（{extension}）' in instructions
