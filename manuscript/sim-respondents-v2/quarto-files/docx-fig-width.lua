-- docx-fig-width.lua
-- Word output only: cap percentage image widths at 85% so full-width figures
-- do not clip on the right margin in ms_template.docx. PDF/HTML are unaffected.

local MAX_PCT = 85

function Image(img)
  if not FORMAT:match("docx") then
    return nil
  end
  local w = img.attributes["width"]
  if not w then
    return nil
  end
  local pct = tonumber(w:match("^%s*([%d%.]+)%%%s*$"))
  if pct and pct > MAX_PCT then
    img.attributes["width"] = tostring(MAX_PCT) .. "%"
    return img
  end
  return nil
end
