from typing import Union
import gc
import os
import traceback
from pathlib import Path
import numpy as np
import faiss
import tempfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from hist2query.process.download import (
    process_tcga_slide,
    get_hf_projects,
    subsample_slides_by_project,
    download_hf_file)
from hist2query.utils import set_tcga_projects_include


def train_index(
    repo_hf: str="W8Yi/tcga-wsi-uni2h-features",
    output_index: Union[str, Path, None]="tcga_uni_trained.index",
    nlist: int=8192,
    m_quantization: int=96,
    nbits: int=8,
    slide_prop: Union[int, float]=0.25,
    patches_per_slide: Union[int, None]=100,
    min_slides_project: Union[int, None]=25,
    max_slides_project: Union[int, None]=75,
    workers: int=16,
    hf_token: Union[str, None]=None,
    remove_after_processing: bool=True,
    types_include: Union[str,None]=None,
    types_exclude: Union[str,None]=None):

    projects_default = get_hf_projects(repo_hf)
    project_names_keep = set_tcga_projects_include(types_include, types_exclude)
    projects_keep = {key: value for key, value in projects_default.items() if key in project_names_keep}

    sampled = subsample_slides_by_project(projects_keep, slide_prop, min_slides_project, max_slides_project)

    max_on_disk = workers
    train_embeddings = []
    with tempfile.TemporaryDirectory() as tmpdir:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            todo = iter(sampled)
            pending = set()

            def top_up():
                while len(pending) < max_on_disk:
                    path = next(todo, None)
                    if path is None:
                        return
                    pending.add(pool.submit(download_hf_file, path, repo_hf, tmpdir, hf_token))

            top_up()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.discard(future)
                    local_path = None
                    try:
                        result = future.result()
                        if result is None:
                            continue
                        dl_path, local_path = result
                        sam_name, project_name = str(dl_path).split("/features/")[1], str(dl_path).split("/features/")[0]
                        result = process_tcga_slide(local_path, sam_name, project_name, patches_per_slide, True)
                        train_embeddings.append(result)
                        del result
                        gc.collect()
                    except Exception:
                        traceback.print_exc()
                    finally:
                        if remove_after_processing and local_path and os.path.exists(local_path):
                            os.remove(local_path)
                top_up()

    train_embeddings = np.concatenate(train_embeddings)
    faiss.normalize_L2(train_embeddings)
    quantizer = faiss.IndexFlatIP(train_embeddings.shape[1])

    index = faiss.IndexIVFPQ(quantizer, train_embeddings.shape[1], nlist, m_quantization,
        nbits, faiss.METRIC_INNER_PRODUCT)

    index.train(train_embeddings)

    faiss.write_index(index, output_index)
