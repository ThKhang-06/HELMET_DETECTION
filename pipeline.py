import cv2
import numpy as np

def hieu_chinh_gamma(anh, gamma):

    bang_tra = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)

    return cv2.LUT(anh, bang_tra)

def lien_ket(p, m, ngang, doc):
    px1, py1, px2, py2 = p
    mx1, my1, mx2, my2 = m
    pw, ph, mw, mh = px2-px1, py2-py1, mx2-mx1, my2-my1
    if min(pw, ph, mw, mh) <= 0:
        return None
    gx = max(0, min(px2,mx2)-max(px1,mx1))/min(pw,mw)
    gy = max(0, min(py2,my2)-max(py1,my1))/min(ph,mh)
    if gx >= ngang and gy >= doc and (py1+py2)/2 < (my1+my2)/2:
        return {"overlap_x":gx,"overlap_y":gy}
    return None

def loc_doi_tuong(nguoi, xe, cfg):
    persons = [{**p,"id":f"P{i:03d}"} for i,p in enumerate(nguoi,1) if p["confidence"] >= cfg["conf_nguoi"]]
    motorcycles = [{**m,"id":f"M{i:03d}"} for i,m in enumerate(xe,1) if m["confidence"] >= cfg["conf_xe"]]
    riders = []
    for p in persons:
        for m in motorcycles:
            kq = lien_ket(p["bbox"],m["bbox"],cfg["nguong_ngang"],cfg["nguong_doc"])
            if kq is not None:
                riders.append({**p,"person_id":p["id"],"id":f"R{len(riders)+1:03d}","motorcycle_id":m["id"],**kq})
                break
    return persons,motorcycles,riders
